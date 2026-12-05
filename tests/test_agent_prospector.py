# Запуск з кореня: PYTHONPATH=. python tests/test_agent_prospector.py
from src.prospector import clean_leads, is_generic_business_email, _extract_json_list
from src.agent import generate_letter

# --- фільтр контактів (приватність) ---
assert is_generic_business_email("partners@firma.ua") and is_generic_business_email("HR@firma.com")
assert not is_generic_business_email("ivan.petrenko@firma.ua") and not is_generic_business_email("garbage")

# --- розбір відповіді LLM (з ```json, текстом навколо, дублями) ---
llm = '''Ось список:
```json
[{"name":"Acme UA","website":"https://acme.ua","industry":"IT","size":"large","contact_email":"ivan.p@acme.ua","contact_page":"https://acme.ua/contact"},
 {"name":"Acme UA","website":"https://www.acme.ua/en"},
 {"name":"BetaBank","website":"javascript:alert(1)","contact_email":"partners@beta.ua","size":"huge"},
 {"name":"Known Co"}, {"no_name": 1}]
```'''
leads = clean_leads(_extract_json_list(llm), known_names=["Known Co"], allowed_industries=["IT", "Банкінг"])
assert [l["name"] for l in leads] == ["Acme UA", "BetaBank"], leads
assert leads[0]["contact_email"] is None and leads[0]["contact_page"] == "https://acme.ua/contact"   # особистий email відкинуто
assert leads[1]["website"] is None and leads[1]["size"] == "medium" and leads[1]["contact_email"] == "partners@beta.ua"
assert _extract_json_list("нічого не знайшов") == []

# --- лист без ключа (шаблон) ---
ev = dict(name="Hack KPI 2026", type="hackathon", audience_size=300, description="Хакатон")
r = generate_letter(ev, dict(name="АкмеТех", industry="IT"), "gold", client=None)
assert r["subject"] and "АкмеТех" in r["body"] and "Gold" in r["body"]
print("OK: фільтр контактів, парсинг відповіді LLM, дедуплікація, шаблон листа ->", r["source"])

# --- шляхи з Claude через підставний клієнт ---
from types import SimpleNamespace as NS
from src.prospector import ClaudeWebProspector, to_company_records

class FakeClient:
    def __init__(self, text): self.messages = NS(create=lambda **kw: (setattr(self, "kw", kw), NS(content=[NS(type="server_tool_use"), NS(type="text", text=text)]))[1])

fc = FakeClient("Тема: Партнерство з АкмеТех\n\nДоброго дня, команда АкмеТех! ...")
r = generate_letter(ev, dict(name="АкмеТех", industry="IT"), "silver", client=fc)
assert r["subject"] == "Партнерство з АкмеТех" and r["body"].startswith("Доброго дня") and r["source"] != "template"
assert "Не вигадуй" in fc.kw["system"] or "ТІЛЬКИ факти" in fc.kw["system"]

fc2 = FakeClient('[{"name":"Нова Компанія","website":"https://nova.ua","industry":"IT","size":"large","hires_students":true,"contact_email":"info@nova.ua","description":"ІТ-аутсорсинг, наймає студентів"}]')
found = ClaudeWebProspector(client=fc2).find(ev | dict(topics=["ai"], budget_needed=8000), allowed_industries=["IT"])
assert fc2.kw["tools"][0]["name"] == "web_search" and found[0]["contact_email"] == "info@nova.ua"

# --- скоринг знайдених в інтернеті компаній пайплайном ---
from src.pipeline import SponsorSystem
S = SponsorSystem(backend="tfidf").fit()
recs = to_company_records(found, S.matcher, S.companies)
event = dict(description="Хакатон зі штучного інтелекту, 300 учасників", type="hackathon", audience_size=300, budget_needed=8000)
R = S.recommend(event, external=recs)
row = R[R.company_id == "x001"].iloc[0]
assert row.source.startswith("інтернет") and 0 <= row.p <= 1 and len(R) == len(S.companies) + 1
print("OK: Claude-шляхи (mock), зовнішні компанії скоряться:", row["name"], round(row.p, 3))
