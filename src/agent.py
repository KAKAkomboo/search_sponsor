"""LLM-агент: персоналізований лист-пропозиція для компанії.
Без ANTHROPIC_API_KEY працює шаблонний фолбек (щоб демо не ламалось)."""
from .llm import MODEL, get_client, text_of
from .optimizer import PACKAGES

SYSTEM = """Ти — координатор з партнерств студентської організації. Пишеш короткий, щирий і конкретний
лист-пропозицію потенційному спонсору.
Правила:
- Використовуй ТІЛЬКИ факти з наданих даних. Не вигадуй минулу співпрацю, цифри, імена людей, нагороди.
- Звертайся до команди компанії загалом («Доброго дня, команда {назва}»), бо імені контактної особи немає.
- Поясни, чому саме цей івент підходить саме цій компанії (зв'язок за темою/аудиторією).
- Назви запропонований пакет і що він включає; ціну згадай один раз.
- Тон: ввічливий, діловий, без пафосу. Обсяг: 120–180 слів. Мова: {lang}.
- Формат відповіді: перший рядок «Тема: ...», далі порожній рядок і текст листа. Підпис: [Ім'я], [Організація], [Контакти]."""


def _template(event, company, package):
    pk = PACKAGES[package]
    perks = "\n".join(f"  • {p}" for p in pk["perks"])
    subject = f"Партнерство: {event.get('name', 'студентський івент')} × {company['name']}"
    body = (f"Доброго дня, команда {company['name']}!\n\n"
            f"Ми організовуємо «{event.get('name', 'студентський івент')}» ({event['type']}, ≈{event['audience_size']} учасників). "
            f"Тематика заходу перегукується з діяльністю вашої компанії ({company.get('industry', '')}), "
            f"тому ми запрошуємо вас стати партнером.\n\n"
            f"Пропонуємо пакет {package.capitalize()} (${pk['price']}):\n{perks}\n\n"
            f"Будемо раді обговорити деталі у зручному для вас форматі.\n\n"
            f"З повагою,\n[Ім'я], [Організація], [Контакти]")
    return dict(subject=subject, body=body, source="template")


def generate_letter(event: dict, company: dict, package: str, language="українською", client=None) -> dict:
    """event: name?, type, audience_size, budget_needed, description; company: name, industry, description."""
    client = client or get_client()
    if client is None:
        return _template(event, company, package)
    pk = PACKAGES[package]
    facts = (f"ІВЕНТ: {event.get('name', '(назва ще не визначена)')}; тип: {event['type']}; "
             f"аудиторія: {event['audience_size']}; опис: {event['description']}\n"
             f"КОМПАНІЯ: {company['name']}; індустрія: {company.get('industry', 'невідомо')}; "
             f"опис: {company.get('description', '')}\n"
             f"ПАКЕТ: {package}, ${pk['price']}; включає: {'; '.join(pk['perks'])}")
    try:
        resp = client.messages.create(model=MODEL, max_tokens=800, system=SYSTEM.replace("{lang}", language),
                                      messages=[{"role": "user", "content": facts}])
        text = text_of(resp).strip()
        first, _, rest = text.partition("\n")
        subject = first.removeprefix("Тема:").strip() if first.lower().startswith("тема") else "Пропозиція партнерства"
        return dict(subject=subject, body=(rest if first.lower().startswith("тема") else text).strip(), source=MODEL)
    except Exception as e:  # мережа/ключ/ліміти — не валимо демо
        out = _template(event, company, package)
        out["source"] = f"template (Claude недоступний: {type(e).__name__})"
        return out
