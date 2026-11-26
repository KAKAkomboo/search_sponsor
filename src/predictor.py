"""CatBoost: P(компанія погодиться спонсорувати івент)."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

CAT = ["industry", "size", "event_type"]
NUM = ["similarity", "employees", "hires_students", "past_sponsor_count",
       "audience_size", "budget_needed", "ask_ratio"]
FEATURES = NUM + CAT
AVG_SIZE_BUDGET = {"small": 4000, "medium": 9000, "large": 20000}  # орієнтовна "ємність" компанії


def pair_features(companies, events, matcher, pairs: pd.DataFrame) -> pd.DataFrame:
    cidx = {c["id"]: i for i, c in enumerate(companies)}
    ev = {e["id"]: e for e in events}
    rows = []
    for eid, cid in zip(pairs.event_id, pairs.company_id):
        c, e = companies[cidx[cid]], ev[eid]
        rows.append(dict(
            event_id=eid, company_id=cid,
            similarity=float(matcher.similarity(eid)[cidx[cid]]),
            employees=c["employees"], hires_students=int(c["hires_students"]),
            past_sponsor_count=c["past_sponsor_count"], industry=c["industry"], size=c["size"],
            audience_size=e["audience_size"], budget_needed=e["budget_needed"], event_type=e["type"],
            ask_ratio=e["budget_needed"] / AVG_SIZE_BUDGET[c["size"]]))
    return pd.DataFrame(rows)


def precision_at_k(df, score_col, k=5):
    vals = [g.sort_values(score_col, ascending=False).head(k).success.mean() for _, g in df.groupby("event_id")]
    return float(np.mean(vals))


class SponsorPredictor:
    def __init__(self, seed=42):
        self.model = CatBoostClassifier(iterations=400, depth=5, learning_rate=0.05, verbose=0,
                                        random_seed=seed, cat_features=CAT)

    def evaluate(self, X: pd.DataFrame, y: pd.Series, seed=42) -> dict:
        """Спліт ПО ІВЕНТАХ: тест містить івенти, яких модель не бачила (без витоку)."""
        tr, te = next(GroupShuffleSplit(test_size=0.25, random_state=seed).split(X, y, X.event_id))
        self.model.fit(X.iloc[tr][FEATURES], y.iloc[tr])
        test = X.iloc[te].copy(); test["success"] = y.iloc[te].values
        test["p"] = self.model.predict_proba(test[FEATURES])[:, 1]
        return {
            "auc_catboost": roc_auc_score(test.success, test.p),
            "auc_cosine_only": roc_auc_score(test.success, test.similarity),
            "p@5_catboost": precision_at_k(test, "p"),
            "p@5_cosine_only": precision_at_k(test, "similarity"),
            "p@5_random": test.success.mean(),
        }

    def fit(self, X, y):
        self.model.fit(X[FEATURES], y); return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X[FEATURES])[:, 1]

    def importances(self) -> pd.Series:
        return pd.Series(self.model.get_feature_importance(), index=FEATURES).sort_values(ascending=False)
