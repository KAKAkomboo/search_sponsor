"""GraphSAGE для link prediction (company–event) на чистому NumPy.

Чому NumPy: граф маленький (~150 вузлів), а залежність від torch/PyG не потрібна.
Архітектура:  H1 = ReLU(X Ws1 + (A X) Wn1 + b1);  H2 = H1 Ws2 + (A H1) Wn2 + b2
Декодер:      logit = w · (h_company ⊙ h_event) + b0
Навчання:     BCE + Adam; на кожній епосі ~50% навчальних івентів — "message" (їхні ребра
              у графі), решта — "supervision" (cold-start, ребер немає), щоб не було витоку мітки.
"""
import numpy as np
import pandas as pd


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


class SageLinkPredictor:
    def __init__(self, hidden=32, out=16, lr=0.02, wd=1e-2, epochs=250, msg_frac=0.5, seed=0):
        self.h, self.o, self.lr, self.wd = hidden, out, lr, wd
        self.epochs, self.msg_frac, self.seed = epochs, msg_frac, seed
        self.P = None

    # ---------- параметри ----------
    def _init(self, F):
        r = np.random.RandomState(self.seed)
        g = lambda a, b: r.randn(a, b) * np.sqrt(2.0 / (a + b))
        self.P = dict(Ws1=g(F, self.h), Wn1=g(F, self.h), b1=np.zeros(self.h),
                      Ws2=g(self.h, self.o), Wn2=g(self.h, self.o), b2=np.zeros(self.o),
                      w=r.randn(self.o) * 0.3, b0=np.zeros(1))

    # ---------- forward / backward ----------
    def _forward(self, X, A, P=None):
        P = P or self.P
        M1 = A @ X
        Z1 = X @ P["Ws1"] + M1 @ P["Wn1"] + P["b1"]
        H1 = np.maximum(Z1, 0)
        M2 = A @ H1
        H2 = H1 @ P["Ws2"] + M2 @ P["Wn2"] + P["b2"]
        return dict(X=X, A=A, M1=M1, Z1=Z1, H1=H1, M2=M2, H2=H2)

    def _loss_grads(self, X, A, c, e, y, P=None):
        P = P or self.P
        f = self._forward(X, A, P)
        hc, he = f["H2"][c], f["H2"][e]
        z = hc * he
        p = _sigmoid(z @ P["w"] + P["b0"][0])
        n = len(y)
        loss = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
        ds = (p - y) / n
        G = dict(w=z.T @ ds, b0=np.array([ds.sum()]))
        dz = ds[:, None] * P["w"][None, :]
        dH2 = np.zeros_like(f["H2"])
        np.add.at(dH2, c, dz * he)
        np.add.at(dH2, e, dz * hc)
        G["Ws2"], G["Wn2"], G["b2"] = f["H1"].T @ dH2, f["M2"].T @ dH2, dH2.sum(0)
        dH1 = dH2 @ P["Ws2"].T + A.T @ (dH2 @ P["Wn2"].T)
        dZ1 = dH1 * (f["Z1"] > 0)
        G["Ws1"], G["Wn1"], G["b1"] = X.T @ dZ1, f["M1"].T @ dZ1, dZ1.sum(0)
        return loss, G

    # ---------- навчання ----------
    def fit(self, builder, pairs: pd.DataFrame):
        """pairs: event_id, company_id, success (лише навчальні івенти)."""
        r = np.random.RandomState(self.seed)
        self._init(builder.X.shape[1])
        m = {k: np.zeros_like(v) for k, v in self.P.items()}
        v = {k: np.zeros_like(x) for k, x in self.P.items()}
        events = pairs.event_id.unique()
        by_event = {eid: g for eid, g in pairs.groupby("event_id")}
        for t in range(1, self.epochs + 1):
            msg = set(r.choice(events, size=max(1, int(len(events) * self.msg_frac)), replace=False))
            pos_edges = [(eid, cid) for eid in msg
                         for cid in by_event[eid].company_id[by_event[eid].success == 1]]
            sup = pd.concat([by_event[eid] for eid in events if eid not in msg])
            X, A, _ = builder.graph(pos_edges)
            c = np.array([builder.cid[i] for i in sup.company_id])
            e = np.array([builder.eid[i] for i in sup.event_id])
            _, G = self._loss_grads(X, A, c, e, sup.success.values.astype(float))
            for k in self.P:  # Adam
                g = G[k] + self.wd * self.P[k]
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                self.P[k] -= self.lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        self.pos_edges = [(a, b) for a, b in zip(pairs.event_id[pairs.success == 1], pairs.company_id[pairs.success == 1])]
        return self

    # ---------- інференс ----------
    def embeddings(self, X, A):
        return self._forward(X, A)["H2"]

    def _tta_graphs(self, builder, extra_events=(), n=10):
        """Інференс на n випадкових підграфах (кожен містить ~msg_frac навчальних івентів) —
        так само, як на навчанні. Без цього скори 'насичуються' (зсув розподілу)."""
        r = np.random.RandomState(12345)
        events = sorted({e for e, _ in self.pos_edges})
        for _ in range(n):
            msg = set(r.choice(events, size=max(1, int(len(events) * self.msg_frac)), replace=False))
            yield builder.graph([(e, c) for e, c in self.pos_edges if e in msg], extra_events)

    def score_pairs(self, builder, pairs: pd.DataFrame, tta=10) -> np.ndarray:
        """Оцінка відомих пар (cold-start: ребер цих івентів у графі немає, якщо їх не було в навчанні)."""
        c = np.array([builder.cid[i] for i in pairs.company_id])
        e = np.array([builder.eid[i] for i in pairs.event_id])
        out = [_sigmoid((H[c] * H[e]) @ self.P["w"] + self.P["b0"][0])
               for X, A, _ in self._tta_graphs(builder, n=tta) for H in [self.embeddings(X, A)]]
        return np.mean(out, axis=0)

    def score_new_event(self, builder, event: dict, tta=10) -> np.ndarray:
        """Оцінка всіх компаній для НОВОГО івента (event: id, description, topics)."""
        n_c, out = len(builder.companies), []
        for X, A, idx in self._tta_graphs(builder, [event], n=tta):
            H = self.embeddings(X, A)
            out.append(_sigmoid((H[:n_c] * H[idx[event["id"]]]) @ self.P["w"] + self.P["b0"][0]))
        return np.mean(out, axis=0)


def oof_scores(builder, pairs: pd.DataFrame, k=4, seed=0, **kw) -> np.ndarray:
    """Out-of-fold GNN-оцінки для навчальних пар: кожна група івентів оцінюється моделлю,
    яка її не бачила. Потрібно, щоб XGBoost не вчився на 'підглянутих' GNN-скорах."""
    r = np.random.RandomState(seed)
    events = pairs.event_id.unique()
    folds = np.array_split(r.permutation(events), k)
    out = np.zeros(len(pairs))
    for f in folds:
        mask = pairs.event_id.isin(f).values
        model = SageLinkPredictor(seed=seed, **kw).fit(builder, pairs[~mask])
        out[mask] = model.score_pairs(builder, pairs[mask])
    return out
