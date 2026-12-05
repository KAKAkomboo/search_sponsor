"""Повний прогін: оцінка 4 підходів + демо-рекомендація + оптимальний план пакетів.
Запуск з кореня:  python -m scripts.run_full [--backend auto|st|tfidf]
"""
import argparse
from src.optimizer import optimize_packages
from src.pipeline import SponsorSystem

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/synthetic")
ap.add_argument("--backend", default="auto")
a = ap.parse_args()

sys_ = SponsorSystem(a.data, a.backend)
print(f"Embeddings: {sys_.matcher.emb.backend}\n\n=== Оцінка (середнє по 3 спліт-ах по івентах) ===")
print(sys_.evaluate().to_string())

sys_.fit()
event = dict(description="Хакатон для студентів зі штучного інтелекту та кібербезпеки, 300 учасників, Київ",
             type="hackathon", audience_size=300, budget_needed=8000)
R = sys_.recommend(event)
print(f"\n=== Новий івент: {event['description']}\nТеми (авто): {sys_.prepare_event(event)['topics']}\n")
print(R.head(10).round(3).to_string(index=False))
print("\nНеочевидні кандидати (GNN бачить, текст — ні):")
print(R[R.non_obvious][["name", "industry", "similarity", "gnn_score", "p"]].round(3).to_string(index=False) or "—")

plan, summ = optimize_packages(R.head(30), R.head(30).p.values, event["budget_needed"])
print("\n=== Оптимальний план пакетів ===")
print(plan.to_string(index=False)); print(summ)
