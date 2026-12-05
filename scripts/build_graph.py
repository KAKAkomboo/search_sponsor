"""Будує граф знань і зберігає його (вузли, ребра, ознаки) у data/processed/.
Запуск з кореня:  python -m scripts.build_graph [--backend tfidf]
"""
import argparse
from pathlib import Path
import numpy as np
from src.pipeline import SponsorSystem

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/synthetic")
ap.add_argument("--backend", default="auto")
a = ap.parse_args()

S = SponsorSystem(a.data, a.backend)
pos = [(e, c) for e, c, s in zip(S.hist.event_id, S.hist.company_id, S.hist.success) if s == 1]
X, A, _ = S.builder.graph(pos)
b = S.builder
print(f"Вузли: {b.N} (компаній {len(S.companies)}, івентів {len(S.events)}, тем {len(b.topics)}, індустрій {len(b.industries)})")
print(f"Ребра: статичні {len(b.static_edges)} + спонсорства {len(pos)} = {len(b.static_edges) + len(pos)}")
print(f"Ознаки вузлів: {X.shape[1]} вимірів")
out = Path("data/processed"); out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / "graph.npz", X=X, A=A)
print(f"Збережено -> {out / 'graph.npz'}")
