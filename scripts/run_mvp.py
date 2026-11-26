"""End-to-end MVP: embeddings -> ранжування -> CatBoost -> топ компаній з ймовірностями.
Запуск з кореня проєкту:  python -m scripts.run_mvp [--backend auto|st|tfidf]
"""
import argparse, itertools
import pandas as pd
from src.matcher import Matcher, load_data
from src.predictor import SponsorPredictor, pair_features

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/synthetic")
ap.add_argument("--backend", default="auto")
a = ap.parse_args()

companies, events, hist = load_data(a.data)
matcher = Matcher(companies, events, backend=a.backend)
print(f"Embeddings backend: {matcher.emb.backend}\n")

X = pair_features(companies, events, matcher, hist)
y = hist.success

print("=== Оцінка на нових івентах (group split) ===")
pred = SponsorPredictor()
for k, v in pred.evaluate(X, y).items():
    print(f"{k:18s} {v:.3f}")
pred.fit(X, y)
print("\nВажливість фічей:\n", pred.importances().round(1).to_string())

# --- демо: новий івент з довільного опису ---
text = ("Хакатон для студентів з штучного інтелекту та кібербезпеки, "
        "300 учасників, Київ, потрібен бюджет 8000 USD")
print(f"\n=== Новий івент ===\n{text}\n")
top = matcher.rank(event_text=text, top_k=10)
new_event = {"id": "NEW", "type": "hackathon", "audience_size": 300, "budget_needed": 8000}
cidx = {c["id"]: c for c in companies}
sims = dict(zip(top.company_id, top.similarity))
rows = []
for cid in top.company_id:
    c = cidx[cid]
    rows.append(dict(company_id=cid, similarity=sims[cid], employees=c["employees"],
                     hires_students=int(c["hires_students"]), past_sponsor_count=c["past_sponsor_count"],
                     industry=c["industry"], size=c["size"], audience_size=300, budget_needed=8000,
                     event_type="hackathon",
                     ask_ratio=8000 / {"small": 4000, "medium": 9000, "large": 20000}[c["size"]]))
df = pd.DataFrame(rows)
df["P(success)"] = pred.predict_proba(df).round(3)
df["name"] = [cidx[i]["name"] for i in df.company_id]
print(df.sort_values("P(success)", ascending=False)[["name", "industry", "size", "similarity", "P(success)"]]
      .to_string(index=False))
