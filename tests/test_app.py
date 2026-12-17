# Запуск з кореня: PYTHONPATH=. python tests/test_app.py
import json, os, shutil
os.environ.pop("ANTHROPIC_API_KEY", None)
from streamlit.testing.v1 import AppTest

# база партнерів з однією компанією (бекап реального файлу, щоб тест його не зіпсував)
reg = "data/partners.json"
backup = open(reg, encoding="utf-8").read() if os.path.exists(reg) else None
json.dump([{"id": "p0001", "name": "ТестПартнер", "status": "наявний партнер", "industry": "IT", "size": "large",
            "hires_students": True, "website": "https://test.ua/", "contact_email": "info@test.ua", "contact_page": None,
            "description": "ІТ-компанія, розробка ПЗ, штучний інтелект", "evidence": "", "evidence_url": None,
            "sponsored_events": ["HackLviv"], "sources": [], "times_seen": 1, "first_seen": "2026-12-01",
            "last_seen": "2026-12-01", "notes": ""}], open(reg, "w", encoding="utf-8"), ensure_ascii=False)
try:
    at = AppTest.from_file("../app.py", default_timeout=240).run()
    assert not at.exception, at.exception
    at.sidebar.selectbox[0].set_value("tfidf").run()
    [b for b in at.button if "Підібрати" in b.label][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    print("tabs:", [t.label for t in at.tabs])
    print("metrics:", [m.label + "=" + m.value for m in at.metric])
    df = at.dataframe[0].value
    assert "ТестПартнер" in set(df["name"]), "компанія з бази не потрапила в рейтинг"
    print("у рейтингу є компанія з бази:", df[df.name == "ТестПартнер"][["source", "статус"]].values.tolist())
    [b for b in at.button if "лист" in b.label][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    print("letter subject:", [t.value for t in at.text_input if t.label == "Тема"])

    at.sidebar.radio[0].set_value("🗂 База партнерів").run()
    assert not at.exception, [e.value for e in at.exception]
    print("розділ бази, метрики:", [m.label + "=" + m.value for m in at.metric])
finally:
    if backup is None:
        os.remove(reg)
    else:
        open(reg, "w", encoding="utf-8").write(backup)
