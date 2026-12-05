"""Побудова графа знань: компанії, івенти, теми, індустрії.

Вузли:  company | event | topic | industry
Ребра:  company–industry, company–topic (інтереси), event–topic,
        company–event (лише УСПІШНІ спонсорства з навчальної вибірки).
Ознаки вузлів: текстовий embedding (стиснутий SVD) + one-hot типу вузла.
"""
import numpy as np
from sklearn.decomposition import TruncatedSVD

NODE_TYPES = ["company", "event", "topic", "industry"]


class GraphBuilder:
    def __init__(self, companies, events, embedder, topic_texts=None, dim=32):
        topic_texts = topic_texts or {}
        self.companies, self.events, self.embedder = companies, events, embedder
        self.topics = sorted({t for c in companies for t in c["interests"]} | {t for e in events for t in e["topics"]})
        self.industries = sorted({c["industry"] for c in companies})
        self.topic_texts = {t: topic_texts.get(t, t) for t in self.topics}

        self.cid = {c["id"]: i for i, c in enumerate(companies)}
        off = len(companies)
        self.eid = {e["id"]: off + i for i, e in enumerate(events)}
        off += len(events)
        self.tid = {t: off + i for i, t in enumerate(self.topics)}
        off += len(self.topics)
        self.iid = {n: off + i for i, n in enumerate(self.industries)}
        self.N = off + len(self.industries)

        texts = ([c["description"] for c in companies] + [e["description"] for e in events]
                 + [self.topic_texts[t] for t in self.topics] + list(self.industries))
        E = embedder.encode(texts)
        self.svd = TruncatedSVD(min(dim, E.shape[1] - 1, len(texts) - 1), random_state=0).fit(E)
        types = ([0] * len(companies) + [1] * len(events) + [2] * len(self.topics) + [3] * len(self.industries))
        self.type_onehot = np.eye(len(NODE_TYPES))[types]
        self.X = self._feats(E, self.type_onehot)

        # статичні ребра (метадані, не мітки)
        s = []
        for c in companies:
            s.append((self.cid[c["id"]], self.iid[c["industry"]]))
            s += [(self.cid[c["id"]], self.tid[t]) for t in c["interests"]]
        for e in events:
            s += [(self.eid[e["id"]], self.tid[t]) for t in e["topics"]]
        self.static_edges = s

    def _feats(self, E, onehot):
        Z = self.svd.transform(E)
        Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
        return np.hstack([Z, onehot])

    def infer_topics(self, text, k=2, min_sim=0.0):
        """Теми для нового івента за схожістю тексту до описів тем."""
        v = self.embedder.encode([text])[0]
        T = self.embedder.encode([self.topic_texts[t] for t in self.topics])
        sims = T @ v
        idx = [i for i in np.argsort(-sims)[:k] if sims[i] > min_sim]
        return [self.topics[i] for i in idx]

    def graph(self, pos_edges=(), extra_events=()):
        """-> (X, A_norm, extra_idx). pos_edges: [(event_id, company_id)], extra_events: нові івенти (dict)."""
        X, N, edges = self.X, self.N, list(self.static_edges)
        extra_idx = {}
        if extra_events:
            E = self.embedder.encode([e["description"] for e in extra_events])
            oh = np.tile(np.eye(len(NODE_TYPES))[1], (len(extra_events), 1))
            X = np.vstack([X, self._feats(E, oh)])
            for j, e in enumerate(extra_events):
                extra_idx[e["id"]] = N + j
                edges += [(N + j, self.tid[t]) for t in e["topics"] if t in self.tid]
            N += len(extra_events)
        for eid, cid in pos_edges:
            edges.append((self.eid[eid], self.cid[cid]))
        A = np.zeros((N, N))
        for i, j in edges:
            A[i, j] = A[j, i] = 1.0
        A /= np.maximum(A.sum(1, keepdims=True), 1.0)   # row-normalised (mean aggregator)
        return X, A, extra_idx
