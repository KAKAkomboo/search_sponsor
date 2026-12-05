"""XGBoost: P(компанія погодиться спонсорувати івент)."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

CAT = ["industry", "size", "event_type"]
NUM = ["similarity", "employees", "hires_students", "past_sponsor_count",
       "audience_size", "budget_needed", "ask_ratio"]
FEATURES = NUM + CAT
AVG_SIZE_BUDGET = {"small": 4000, "medium": 9000, "large": 20000}  # орієнтовна "ємність" компанії


def _row(c, e, sim):
    return dict(
        event_id=e["id"], company_id=c["id"], similarity=float(sim),
        employees=c["employees"], hires_students=int(c["hires_students"]),
        past_sponsor_count=c["past_sponsor_count"], industry=c["industry"], size=c["size"],
        audience_size=e["audience_size"], budget_needed=e["budget_needed"], event_type=e["type"],
        ask_ratio=e["budget_needed"] / AVG_SIZE_BUDGET[c["size"]])


def pair_features(companies, events, matcher, pairs: pd.DataFrame) -> pd.DataFrame:
    """Фічі для відомих пар (івент, компанія) з історії."""
    cidx = {c["id"]: i for i, c in enumerate(companies)}
    ev = {e["id"]: e for e in events}
    sims = {eid: matcher.similarity(eid) for eid in pairs.event_id.unique()}
    return pd.DataFrame([_row(companies[cidx[cid]], ev[eid], sims[eid][cidx[cid]])
                         for eid, cid in zip(pairs.event_id, pairs.company_id)])


def event_frame(companies, event, sims) -> pd.DataFrame:
    """Фічі для НОВОГО івента × список компаній (sims — cosine до кожної)."""
    return pd.DataFrame([_row(c, event, s) for c, s in zip(companies, sims)])


def precision_at_k(df, score_col, k=5):
    vals = [g.sort_values(score_col, ascending=False).head(k).success.mean() for _, g in df.groupby("event_id")]
    return float(np.mean(vals))


class SponsorPredictor:
    def __init__(self, seed=42, extra=()):
        self.seed = seed
        self.features = NUM + list(extra) + CAT
        self.columns = None
        self.model = self._new_model()

    def _new_model(self):
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="logloss", random_state=self.seed)

    def _encode(self, X: pd.DataFrame, fit=False) -> pd.DataFrame:
        """Числові фічі + one-hot для категоріальних (стабільний набір колонок)."""
        enc = pd.get_dummies(X[self.features], columns=CAT, dtype=float)
        if fit:
            self.columns = list(enc.columns)
        return enc.reindex(columns=self.columns, fill_value=0.0)

    def evaluate(self, X: pd.DataFrame, y: pd.Series, seed=42) -> dict:
        """Спліт ПО ІВЕНТАХ: тест містить івенти, яких модель не бачила (без витоку)."""
        tr, te = next(GroupShuffleSplit(test_size=0.25, random_state=seed).split(X, y, X.event_id))
        self.model = self._new_model()
        self.model.fit(self._encode(X.iloc[tr], fit=True), y.iloc[tr])
        test = X.iloc[te].copy(); test["success"] = y.iloc[te].values
        test["p"] = self.model.predict_proba(self._encode(test))[:, 1]
        return {
            "auc_xgboost": roc_auc_score(test.success, test.p),
            "auc_cosine_only": roc_auc_score(test.success, test.similarity),
            "p@5_xgboost": precision_at_k(test, "p"),
            "p@5_cosine_only": precision_at_k(test, "similarity"),
            "p@5_random": test.success.mean(),
        }

    def fit(self, X, y):
        self.model = self._new_model()
        self.model.fit(self._encode(X, fit=True), y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(self._encode(X))[:, 1]

    def importances(self) -> pd.Series:
        """Важливість, згорнута до вихідних фічей (one-hot колонки сумуються)."""
        imp = pd.Series(self.model.feature_importances_ * 100, index=self.columns)
        agg = {}
        for col, v in imp.items():
            base = next((c for c in CAT if col.startswith(c + "_")), col)
            agg[base] = agg.get(base, 0) + v
        return pd.Series(agg).sort_values(ascending=False)
