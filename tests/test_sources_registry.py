# Запуск з кореня: PYTHONPATH=. python tests/test_sources_registry.py
# Краулер і база партнерів на локальних HTML-фікстурах (без інтернету).
import tempfile
from pathlib import Path

from src.registry import PartnerRegistry
from src.sources import Fetcher, extract_partners, text_candidates, update_registry, base_domain

EVENT_PAGE = """<html><head><title>HackLviv 2026 — студентський хакатон</title></head><body>
<nav><a href="https://facebook.com/hacklviv">Facebook</a> <a href="/about">Про нас</a></nav>
<h2>Про захід</h2><p>48 годин, 300 студентів. <a href="https://lpnu.ua">Львівська політехніка</a></p>
<h2>Наші партнери</h2>
<div class="logos">
  <a href="https://www.softserveinc.com/uk-ua"><img src="s.png" alt="SoftServe logo"></a>
  <a href="https://acme.com.ua/"><img src="a.png" alt=""></a>
  <a href="https://t.me/hacklviv"><img src="tg.png" alt="Telegram"></a>
</div>
<h2>Контакти</h2><p><a href="https://randomblog.com/post">Блог</a></p>
<p>Захід проходить за підтримки Carlsberg Ukraine, Diacom Group та адміністрації університету.</p>
</body></html>"""

SITES = {
    "https://hacklviv.org/partners": EVENT_PAGE,
    "https://www.softserveinc.com/": """<html><head><meta name="description" content="SoftServe — ІТ-компанія з українським корінням, розробка ПЗ та консалтинг.">
        <meta property="og:site_name" content="SoftServe"></head><body>
        <a href="mailto:info@softserveinc.com">info@softserveinc.com</a> <a href="mailto:olena.k@softserveinc.com">Олена</a>
        <a href="/uk-ua/contacts">Контакти</a> <p>Стажування та вакансії для студентів</p></body></html>""",
    "https://acme.com.ua/": """<html><head><meta property="og:site_name" content="Акме Інжиніринг">
        <meta name="description" content="Акме — інженерні рішення для енергетики та промисловості."></head>
        <body>Пишіть: partners@acme.com.ua</body></html>""",
    "https://hacklviv.org/robots.txt": "User-agent: *\nDisallow: /private/",
}
calls = []
F = Fetcher(get=lambda u: (calls.append(u), SITES.get(u))[1])

# --- евристичний витяг назв з тексту ---
names = [c["name"] for c in text_candidates("The project was supported by the following partners: Honda, Diacom Group, "
                                            "Carlsberg Ukraine, Trade Union Committee of ZNTU students and the administration.")]
assert names[:3] == ["Honda", "Diacom Group", "Carlsberg Ukraine"] and not any("Committee" in n for n in names), names
assert base_domain("https://www.foo.com.ua/x") == "foo.com.ua" and base_domain("https://a.b.softserveinc.com") == "softserveinc.com"

# --- сторінка партнерів → ліди ---
leads = extract_partners(F, "https://hacklviv.org/partners", "HackLviv 2026")
by = {l["name"]: l for l in leads}
assert set(by) == {"SoftServe", "Акме Інжиніринг", "Carlsberg Ukraine", "Diacom Group"}, list(by)   # без соцмереж, блогу, університету
s = by["SoftServe"]
assert s["contact_email"] == "info@softserveinc.com"                      # особистий email відкинуто
assert s["contact_page"].endswith("/uk-ua/contacts") and s["hires_students"] and "ІТ-компанія" in s["description"]
assert by["Акме Інжиніринг"]["contact_email"] == "partners@acme.com.ua"
assert all(l["sponsored_events"] == ["HackLviv 2026"] for l in leads)
assert not any("private" in c for c in calls)
print("OK: краулер —", sorted(by))

# --- база: поповнення, дедуп, збереження ручних правок ---
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "partners.json"
    R = PartnerRegistry(path)
    r1 = R.upsert(leads, source="HackLviv 2026", today="2026-12-01")
    assert len(r1["added"]) == 4 and not r1["updated"]
    pid = next(it["id"] for it in R.items if it["name"] == "SoftServe")
    R.update(pid, status="в роботі", notes="писали 01.12")
    R.save()

    R2 = PartnerRegistry(path)                                             # перечитали з диска
    again = [dict(name="SoftServe Inc.", website="https://softserveinc.com/careers", description="інше",
                  sponsored_events=["EBEC Lviv"], evidence_url="https://ebec.example/p")]
    r2 = R2.upsert(again + [dict(name="Нова Фірма", website="https://nova.ua")], source="EBEC Lviv", today="2026-12-10")
    assert r2["updated"] == [pid] and len(r2["added"]) == 1 and len(R2.items) == 5
    it = R2.get(pid)
    assert it["status"] == "в роботі" and it["notes"] == "писали 01.12"   # ручне не перезаписано
    assert it["sponsored_events"] == ["HackLviv 2026", "EBEC Lviv"] and it["times_seen"] == 2 and it["last_seen"] == "2026-12-10"
    assert "ІТ-компанія" in it["description"]                              # заповнене поле не затерто
    mid = R2.add_manual("ОріонБанк", "https://orionbank.ua", notes="спонсор 2025")
    assert R2.get(mid)["status"] == "наявний партнер"
    R2.update(R2.items[-2]["id"], status="не підходить")                   # «Нова Фірма»
    R2.save()

    # --- скоринг бази пайплайном ---
    from src.pipeline import SponsorSystem
    S = SponsorSystem(backend="tfidf").fit()
    recs = R2.to_company_records(S.matcher, S.companies)
    assert {r["name"] for r in recs} == {"SoftServe", "Акме Інжиніринг", "Carlsberg Ukraine", "Diacom Group", "ОріонБанк"}
    assert next(r for r in recs if r["name"] == "SoftServe")["past_sponsor_count"] == 2
    ev = dict(description="Хакатон зі штучного інтелекту для студентів, 300 учасників", type="hackathon",
              audience_size=300, budget_needed=8000)
    out = S.recommend(ev, external=recs)
    row = out[out.company_id == pid].iloc[0]
    assert row.status == "в роботі" and 0 <= row.p <= 1 and len(out) == len(S.companies) + 5
    print("OK: база партнерів (upsert/дедуп/статуси/скоринг) — SoftServe P =", round(float(row.p), 3))

    # --- повний цикл оновлення з конфігу (сторінки + пошук по сайтах) ---
    cfg = {"partner_pages": [{"name": "HackLviv 2026", "url": "https://hacklviv.org/partners"},
                             {"name": "вимкнене", "url": "https://x.org", "enabled": False}],
           "site_search": {"enabled": True, "domains": ["dou.ua"], "queries": ["хакатон {topics}"], "results_per_query": 3,
                           "company_profile_patterns": ["dou.ua/companies/"]}}
    fake_search = lambda q, n: [dict(url="https://dou.ua/companies/grammarly/", title="Grammarly | DOU")]
    R3 = PartnerRegistry(Path(d) / "p3.json")
    rep, log = update_registry(R3, cfg, F, topics="ai", searcher=fake_search)
    assert [x["нових"] for x in rep] == [4, 1] and (Path(d) / "p3.json").exists()
    assert R3._find("Grammarly")["contact_page"] == "https://dou.ua/companies/grammarly/"
    print("OK: update_registry —", rep)
