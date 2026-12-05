"""Ранжування компаній під івент за семантичною схожістю (cosine)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .embeddings import Embedder


def load_data(data_dir="data/synthetic"):
    d = Path(data_dir)
    companies = json.loads((d / "companies.json").read_text("utf-8"))
    events = json.loads((d / "events.json").read_text("utf-8"))
    hist = pd.read_csv(d / "sponsorships.csv")
    return companies, events, hist


class Matcher:
    def __init__(self, companies, events, backend="auto"):
        self.companies = companies
        self.events = {e["id"]: e for e in events}
        self.emb = Embedder(backend).fit([c["description"] for c in companies] + [e["description"] for e in events])
        self.C = self.emb.encode([c["description"] for c in companies])
        self.E = {e["id"]: v for e, v in zip(events, self.emb.encode([e["description"] for e in events]))}

    def similarity(self, event_id) -> np.ndarray:
        return self.C @ self.E[event_id]

    def similarity_text(self, text) -> np.ndarray:
        return self.C @ self.emb.encode([text])[0]

    def rank(self, event_text: str = None, event_id: str = None, top_k=10) -> pd.DataFrame:
        """Топ компаній для існуючого івента (event_id) або довільного опису (event_text)."""
        sims = self.similarity(event_id) if event_id else self.C @ self.emb.encode([event_text])[0]
        idx = np.argsort(-sims)[:top_k]
        return pd.DataFrame([{"company_id": self.companies[i]["id"], "name": self.companies[i]["name"],
                              "industry": self.companies[i]["industry"], "similarity": round(float(sims[i]), 3)}
                             for i in idx])
