"""Оптимізація партнерських пакетів (MILP, scipy.optimize.milp).

Для кожної компанії i та пакета k: ймовірність згоди залежить від ціни —
    p(i,k) = p_i * min(1, (comfort_i / price_k) ** ALPHA)
тобто компанія охоче бере пакет у межах її "комфортного" бюджету, а дорожчий — рідше.
Максимізуємо очікуваний дохід  Σ p(i,k) * price_k * x[i,k]  за обмежень:
  • не більше одного пакета на компанію,  • не більше N звернень (ресурс команди FR),
  • ліміти слотів Silver/Gold,  • не більше M компаній з однієї індустрії (диверсифікація).
"""
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

PACKAGES = {
    "bronze": dict(price=500, perks=["логотип на сайті та в соцмережах", "подяка в підсумковому пості"]),
    "silver": dict(price=1500, perks=["усе з Bronze", "стенд/зона бренду на заході", "розсилка учасникам від імені партнера"]),
    "gold": dict(price=4000, perks=["усе з Silver", "статус генерального партнера", "виступ представника на сцені",
                                    "доступ до бази CV учасників (за згодою)"]),
}
COMFORT = {"small": 600, "medium": 1500, "large": 4000}   # "комфортна" сума спонсорства за розміром компанії
ALPHA = 1.5


def package_probability(p, size, price):
    return p * min(1.0, (COMFORT[size] / price) ** ALPHA)


def optimize_packages(cands: pd.DataFrame, probs, budget_needed, max_outreach=10, gold_slots=2,
                      silver_slots=4, max_per_industry=3, mc_draws=5000, seed=0):
    """cands: DataFrame з company_id, name, industry, size; probs — P(успіху) від моделі.
    Повертає (план DataFrame, summary dict)."""
    cands = cands.reset_index(drop=True)
    pk = list(PACKAGES)
    n, K = len(cands), len(pk)
    P = np.array([[package_probability(probs[i], cands["size"][i], PACKAGES[k]["price"]) for k in pk] for i in range(n)])
    price = np.array([PACKAGES[k]["price"] for k in pk], dtype=float)
    ev = P * price[None, :]                                  # очікуваний дохід (n×K)
    idx = lambda i, k: i * K + k
    rows, ub = [], []

    def add(coefs, bound):
        r = np.zeros(n * K)
        for j, v in coefs:
            r[j] = v
        rows.append(r); ub.append(bound)

    for i in range(n):
        add([(idx(i, k), 1) for k in range(K)], 1)                                   # ≤1 пакет на компанію
    add([(idx(i, k), 1) for i in range(n) for k in range(K)], max_outreach)         # ресурс команди
    add([(idx(i, pk.index("gold")), 1) for i in range(n)], gold_slots)
    add([(idx(i, pk.index("silver")), 1) for i in range(n)], silver_slots)
    for ind in cands.industry.unique():                                              # диверсифікація
        add([(idx(i, k), 1) for i in np.where(cands.industry == ind)[0] for k in range(K)], max_per_industry)

    res = milp(c=-ev.ravel(), integrality=np.ones(n * K), bounds=Bounds(0, 1),
               constraints=LinearConstraint(np.array(rows), -np.inf, np.array(ub)))
    if not res.success:
        raise RuntimeError(f"MILP не знайшов розв'язку: {res.message}")
    x = np.round(res.x).reshape(n, K)

    plan = []
    for i in range(n):
        for k in range(K):
            if x[i, k]:
                plan.append(dict(company_id=cands.company_id[i], name=cands["name"][i], industry=cands.industry[i],
                                 size=cands["size"][i], package=pk[k], price_usd=int(price[k]),
                                 p_accept=round(float(P[i, k]), 3), expected_usd=round(float(ev[i, k]), 1)))
    plan = pd.DataFrame(plan).sort_values("expected_usd", ascending=False).reset_index(drop=True)

    rng = np.random.RandomState(seed)                       # Monte Carlo: ймовірність покрити бюджет
    draws = rng.rand(mc_draws, len(plan)) < plan.p_accept.values[None, :]
    totals = (draws * plan.price_usd.values[None, :]).sum(1)
    summary = dict(expected_total_usd=round(float(plan.expected_usd.sum()), 1), budget_needed=budget_needed,
                   coverage=round(float(plan.expected_usd.sum() / budget_needed), 2),
                   p_reach_budget=round(float((totals >= budget_needed).mean()), 3), n_outreach=len(plan))
    return plan, summary
