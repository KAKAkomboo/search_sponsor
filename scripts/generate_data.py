"""Генератор СИНТЕТИЧНИХ даних: компанії, івенти, історія спонсорства.

Усі назви компаній вигадані. Ймовірність успіху залежить від прихованих
правил (афінність індустрії до теми, розмір, найм студентів, запит/бюджет),
які модель має навчитися відновлювати з тексту та фічей.

Запуск:  python scripts/generate_data.py [--out data/synthetic] [--seed 42]
"""
import argparse, json, math, random
from pathlib import Path
import pandas as pd

TOPICS = {
    "ai": "штучний інтелект і машинне навчання",
    "software": "розробка програмного забезпечення",
    "cybersecurity": "кібербезпека",
    "fintech": "фінтех та цифрові платежі",
    "careers": "кар'єрний розвиток і працевлаштування студентів",
    "sustainability": "сталий розвиток і екологія",
    "energy": "енергетика та відновлювані джерела",
    "engineering": "інженерія та технічні кейси",
    "entrepreneurship": "стартапи та підприємництво",
    "sport": "спорт і здоровий спосіб життя",
    "culture": "культура, мистецтво та дозвілля",
    "charity": "волонтерство та благодійність",
    "marketing": "маркетинг, медіа та дизайн",
    "logistics": "логістика та управління ланцюгами постачання",
}
# industry -> (опис, {topic: affinity 0..1})
INDUSTRIES = {
    "IT": ("розробляє програмні продукти та надає ІТ-аутсорсинг",
           {"ai": .9, "software": 1, "cybersecurity": .7, "careers": .8, "entrepreneurship": .5, "engineering": .4}),
    "Банкінг": ("надає банківські та фінансові послуги",
           {"fintech": 1, "careers": .7, "entrepreneurship": .5, "ai": .5, "cybersecurity": .6, "charity": .4}),
    "Телеком": ("надає послуги мобільного зв'язку та інтернету",
           {"software": .6, "cybersecurity": .6, "careers": .6, "ai": .5, "culture": .5, "sport": .4}),
    "Ритейл": ("розвиває мережу роздрібної торгівлі",
           {"marketing": .8, "careers": .5, "logistics": .6, "sustainability": .4, "culture": .5, "sport": .5}),
    "FMCG": ("виробляє продукти харчування та напої",
           {"marketing": .9, "sport": .8, "culture": .7, "sustainability": .6, "charity": .5, "careers": .4}),
    "Енергетика": ("працює у сфері генерації та розподілу електроенергії",
           {"energy": 1, "sustainability": .9, "engineering": .8, "careers": .6}),
    "Автопром": ("виробляє автокомпоненти та транспортні засоби",
           {"engineering": 1, "logistics": .6, "energy": .5, "careers": .6, "sustainability": .4}),
    "Консалтинг": ("надає консалтингові та аудиторські послуги",
           {"careers": 1, "entrepreneurship": .7, "fintech": .5, "marketing": .5, "sustainability": .5, "ai": .4}),
    "EdTech": ("створює освітні онлайн-платформи та курси",
           {"careers": .9, "software": .6, "ai": .6, "entrepreneurship": .6, "culture": .4, "charity": .4}),
    "Фарма": ("виробляє та розповсюджує лікарські засоби",
           {"sport": .8, "charity": .8, "sustainability": .5, "careers": .5, "ai": .3}),
    "Логістика": ("надає транспортні та складські послуги",
           {"logistics": 1, "engineering": .5, "careers": .6, "software": .4, "sustainability": .4}),
    "Медіа": ("працює у сфері медіа, реклами та контенту",
           {"marketing": 1, "culture": .9, "entrepreneurship": .5, "charity": .5, "careers": .4}),
    "Геймдев": ("розробляє відеоігри та інтерактивні продукти",
           {"software": .8, "ai": .7, "culture": .8, "careers": .6, "entrepreneurship": .5, "marketing": .4}),
}
NAME_A = ["Нова", "Дніпро", "Карпат", "Софія", "Лев", "Артем", "Вектор", "Оріон", "Гелікс", "Прайм",
          "Квант", "Лісова", "Синергія", "Еталон", "Зоря", "Атлант", "Бриз", "Фокус", "Мрія", "Лінія"]
NAME_B = {"IT": ["Софт", "Тех", "Лабс", "Діджитал"], "Банкінг": ["Банк", "Кредит", "Фінанс"],
          "Телеком": ["Телеком", "Мобайл", "Нет"], "Ритейл": ["Маркет", "Торг", "Ритейл"],
          "FMCG": ["Фудз", "Продукт", "Напої"], "Енергетика": ["Енерго", "Пауер", "Гід"],
          "Автопром": ["Мотор", "Авто", "Деталь"], "Консалтинг": ["Консалт", "Адвайзорс", "Партнерс"],
          "EdTech": ["Академія", "Скул", "Лерн"], "Фарма": ["Фарм", "Медика", "Лаб"],
          "Логістика": ["Логістик", "Карго", "Транс"], "Медіа": ["Медіа", "Студіо", "Контент"],
          "Геймдев": ["Геймз", "Студіос", "Плей"]}
SIZES = {"small": (20, 150), "medium": (150, 1000), "large": (1000, 8000)}
# тип -> (назви, типові теми, діапазон аудиторії, діапазон бюджету USD)
EVENT_TYPES = {
    "hackathon": (["Hack", "CodeFest", "DevSprint"], ["ai", "software", "cybersecurity", "fintech", "entrepreneurship"], (80, 300), (3000, 12000)),
    "career_fair": (["Career Day", "Job Fair", "Ярмарок кар'єри"], ["careers"], (300, 1500), (2000, 9000)),
    "conference": (["TechConf", "Summit", "Форум"], ["ai", "energy", "sustainability", "fintech", "entrepreneurship"], (150, 800), (4000, 15000)),
    "case_solving": (["Case Cup", "Case Battle", "Кейс-чемпіонат"], ["careers", "engineering", "logistics", "marketing", "entrepreneurship"], (60, 250), (1500, 7000)),
    "sports": (["Спартакіада", "Run", "Студентська ліга"], ["sport", "charity"], (100, 700), (800, 5000)),
    "cultural": (["Фестиваль", "Open Air", "Вечір"], ["culture", "marketing", "charity"], (200, 1500), (1500, 8000)),
    "charity": (["Добро", "Благодійний вечір", "Volunteer Day"], ["charity", "sustainability"], (60, 400), (500, 3000)),
}
CITIES = ["Київ", "Львів", "Харків", "Дніпро", "Одеса", "Вінниця"]
PACKAGES = {"bronze": 500, "silver": 1500, "gold": 4000}


def make_companies(rng, n):
    rows, used = [], set()
    for i in range(n):
        ind = rng.choice(list(INDUSTRIES))
        while True:
            name = rng.choice(NAME_A) + rng.choice(NAME_B[ind])
            if name not in used:
                used.add(name); break
        desc_ind, aff = INDUSTRIES[ind]
        size = rng.choices(list(SIZES), weights=[.35, .4, .25])[0]
        emp = rng.randint(*SIZES[size])
        interests = [t for t, w in aff.items() if rng.random() < w * .8 + .1]
        interests = interests or [max(aff, key=aff.get)]
        hires = rng.random() < (.35 + .25 * (size != "small") + .2 * (aff.get("careers", 0) > .6))
        past = rng.choices([0, 1, 2, 3, 5, 8], weights=[.35, .2, .15, .15, .1, .05])[0]
        desc = (f"Компанія «{name}» {desc_ind}. Працює в Україні, штат близько {emp} співробітників. "
                f"Підтримує ініціативи у сферах: {', '.join(TOPICS[t] for t in interests)}. "
                + ("Активно наймає студентів та випускників." if hires else "Орієнтована на досвідчених фахівців."))
        rows.append(dict(id=f"c{i:03d}", name=name, industry=ind, size=size, employees=emp, hires_students=hires,
                         past_sponsor_count=past, interests=interests, description=desc))
    return rows


def make_events(rng, n):
    rows = []
    for i in range(n):
        etype = rng.choice(list(EVENT_TYPES))
        names, tpool, aud, bud = EVENT_TYPES[etype]
        topics = rng.sample(tpool, k=min(len(tpool), rng.choice([1, 2, 2, 3])))
        audience = rng.randint(*aud)
        budget = round(rng.randint(*bud), -2)
        year = rng.choice([2023, 2024, 2025, 2026])
        name = f"{rng.choice(names)} {rng.choice(['KPI', 'UCU', 'LNU', 'KNU', 'Online', 'Kyiv'])} {year}"
        desc = (f"{name}: захід типу «{etype}» для студентів. Теми: {', '.join(TOPICS[t] for t in topics)}. "
                f"Очікувана аудиторія — {audience} учасників, місто: {rng.choice(CITIES)}.")
        rows.append(dict(id=f"e{i:03d}", name=name, type=etype, topics=topics, audience_size=audience,
                         budget_needed=budget, year=year, description=desc))
    return rows


def success_prob(rng, ev, co):
    aff = INDUSTRIES[co["industry"]][1]
    topical = sum(aff.get(t, 0) for t in ev["topics"]) / len(ev["topics"])
    size_score = {"small": -.4, "medium": 0, "large": .5}[co["size"]]
    ask_ratio = ev["budget_needed"] / {"small": 4000, "medium": 9000, "large": 20000}[co["size"]]
    z = (-2.2 + 3.6 * topical + size_score + .7 * co["hires_students"]
         + .25 * min(co["past_sponsor_count"], 5) + .0006 * ev["audience_size"]
         - 1.2 * ask_ratio + (.5 if ev["type"] == "career_fair" and co["hires_students"] else 0)
         + rng.gauss(0, .5))
    return 1 / (1 + math.exp(-z))


def make_history(rng, companies, events, per_event):
    rows = []
    for ev in events:
        for co in rng.sample(companies, per_event):
            ok = int(rng.random() < success_prob(rng, ev, co))
            pkg = amount = None
            if ok:
                share = ev["budget_needed"] * rng.uniform(.05, .35) * {"small": .6, "medium": 1, "large": 1.5}[co["size"]]
                pkg = min(PACKAGES, key=lambda p: abs(PACKAGES[p] - share))
                amount = PACKAGES[pkg]
            rows.append(dict(event_id=ev["id"], company_id=co["id"], success=ok, package=pkg, amount_usd=amount))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--companies", type=int, default=80)
    ap.add_argument("--events", type=int, default=40)
    ap.add_argument("--per-event", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    companies, events = make_companies(rng, a.companies), make_events(rng, a.events)
    hist = make_history(rng, companies, events, a.per_event)
    (out / "companies.json").write_text(json.dumps(companies, ensure_ascii=False, indent=2), "utf-8")
    (out / "events.json").write_text(json.dumps(events, ensure_ascii=False, indent=2), "utf-8")
    hist.to_csv(out / "sponsorships.csv", index=False)
    print(f"{len(companies)} компаній, {len(events)} івентів, {len(hist)} пар, "
          f"success rate = {hist.success.mean():.2%} -> {out}")
