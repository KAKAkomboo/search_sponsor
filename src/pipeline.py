"""Єдина точка входу: дані → embeddings → граф/GNN → XGBoost → рекомендації → пакети."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from .gnn import SageLinkPredictor, oof_scores
from .graph import GraphBuilder
from .matcher import Matcher, load_data
from .predictor import SponsorPredictor, event_frame, pair_features, precision_at_k

try:  # опис тем використовуємо для кращого пошуку тем; якщо немає — ключі як текст
    from scripts.generate_data import TOPICS as TOPIC_TEXTS
except Exception:
    TOPIC_TEXTS = {}


class SponsorSystem:
    def __init__(self, data_dir="data/synthetic", backend="auto", seed=42):
        self.seed = seed
        self.companies, self.events, self.hist = load_data(data_dir)
        self.matcher = Matcher(self.companies, self.events, backend=backend)
        self.builder = GraphBuilder(self.companies, self.events, self.matcher.emb, TOPIC_TEXTS)
        self.X = pair_features(self.companies, self.events, self.matcher, self.hist)
        self.y = self.hist.success.reset_index(drop=True)
        self.cidx = {c["id"]: c for c in self.companies}

    # ------------------------------------------------------------------ оцінка
    def evaluate(self, n_splits=3) -> pd.DataFrame:
        """Середнє по n спліт-ах ПО ІВЕНТАХ. Порівнюємо 4 підходи."""
        res = []
        for s in range(n_splits):
            tr, te = next(GroupShuffleSplit(test_size=0.25, random_state=self.seed + s).split(self.X, self.y, self.X.event_id))
            Xtr, Xte = self.X.iloc[tr].reset_index(drop=True), self.X.iloc[te].reset_index(drop=True)
            ytr, yte = self.y.iloc[tr].reset_index(drop=True), self.y.iloc[te].reset_index(drop=True)
            pairs_tr = Xtr[["event_id", "company_id"]].assign(success=ytr.values)
            Xtr["gnn_score"] = oof_scores(self.builder, pairs_tr, seed=s)
            gnn = SageLinkPredictor(seed=s).fit(self.builder, pairs_tr)
            Xte["gnn_score"] = gnn.score_pairs(self.builder, Xte[["event_id", "company_id"]])
            Xte["success"] = yte.values
            base = SponsorPredictor(self.seed).fit(Xtr, ytr)
            full = SponsorPredictor(self.seed, extra=["gnn_score"]).fit(Xtr, ytr)
            Xte["p_base"], Xte["p_full"] = base.predict_proba(Xte), full.predict_proba(Xte)
            for name, col in [("Cosine similarity (baseline)", "similarity"), ("GNN (GraphSAGE) сам по собі", "gnn_score"),
                              ("XGBoost (без графа)", "p_base"), ("XGBoost + GNN-фіча", "p_full")]:
                res.append(dict(model=name, split=s, auc=roc_auc_score(Xte.success, Xte[col]),
                                p_at_5=precision_at_k(Xte, col)))
            res.append(dict(model="Random", split=s, auc=0.5, p_at_5=float(Xte.success.mean())))
        return res and pd.DataFrame(res).groupby("model", sort=False)[["auc", "p_at_5"]].mean().round(3)

    # ------------------------------------------------------------------ фінальне навчання
    def fit(self):
        pairs = self.X[["event_id", "company_id"]].assign(success=self.y.values)
        Xg = self.X.copy()
        Xg["gnn_score"] = oof_scores(self.builder, pairs, seed=self.seed)
        self.gnn = SageLinkPredictor(seed=self.seed).fit(self.builder, pairs)
        self.pred_base = SponsorPredictor(self.seed).fit(self.X, self.y)
        self.pred_full = SponsorPredictor(self.seed, extra=["gnn_score"]).fit(Xg, self.y)
        return self

    # ------------------------------------------------------------------ рекомендації
    def prepare_event(self, event: dict) -> dict:
        e = dict(event); e.setdefault("id", "NEW")
        if not e.get("topics"):
            e["topics"] = self.builder.infer_topics(e["description"], k=2)
        return e

    def recommend(self, event: dict, external=None) -> pd.DataFrame:
        """Усі компанії (внутрішні + опційно знайдені в інтернеті) з P(успіху).
        Внутрішні: XGBoost+GNN. Зовнішні (їх немає в графі): XGBoost без GNN, прапорець estimated."""
        e = self.prepare_event(event)
        sims = self.matcher.similarity_text(e["description"])
        F = event_frame(self.companies, e, sims)
        F["gnn_score"] = self.gnn.score_new_event(self.builder, e)
        F["p"] = self.pred_full.predict_proba(F)
        F["name"] = [c["name"] for c in self.companies]
        F["source"] = "демо-база (синтетика)"
        # «неочевидність»: GNN високо, а текстова схожість низько
        F["gnn_rank"] = F.gnn_score.rank(ascending=False)
        F["sim_rank"] = F.similarity.rank(ascending=False)
        F["non_obvious"] = (F.gnn_rank <= 10) & (F.sim_rank > 25)
        out = [F]
        if external:
            X = self.external_frame(e, external)
            X["p"] = self.pred_base.predict_proba(X)
            X["source"] = ["база партнерів" if x.get("status") else "інтернет (оцінка)" for x in external]
            X["status"] = [x.get("status", "") for x in external]
            out.append(X)
        cols = ["company_id", "name", "industry", "size", "source", "status", "similarity", "gnn_score", "p", "non_obvious"]
        R = pd.concat(out, ignore_index=True)
        for c in cols:
            if c not in R:
                R[c] = np.nan if c in ("gnn_score",) else False if c == "non_obvious" else ""
        R["status"] = R["status"].fillna("")
        R["non_obvious"] = R["non_obvious"].fillna(False).astype(bool)
        return R[cols].sort_values("p", ascending=False).reset_index(drop=True)

    def external_frame(self, event, external: list[dict]) -> pd.DataFrame:
        """external — записи з prospector.to_company_records (мають id, name, industry, size, description...)."""
        sims = self.matcher.emb.encode([x["description"] for x in external]) @ self.matcher.emb.encode([event["description"]])[0]
        X = event_frame(external, event, sims)
        X["name"] = [x["name"] for x in external]
        return X
