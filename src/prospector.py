"""Пошук ДОДАТКОВИХ потенційних партнерів в інтернеті + публічні контакти.

Два бекенди:
  • ClaudeWebProspector — Claude API з вбудованим інструментом web_search (потрібен ANTHROPIC_API_KEY);
    повертає структурований список з доказами (джерела) — найякісніший варіант.
  • DdgsProspector — без ключа: пошук DuckDuckGo (пакет `ddgs`) + витяг загальних контактів зі сторінок.
    Дає "сирі" ліди нижчої якості.

ПРИВАТНІСТЬ: зберігаємо лише КОРПОРАТИВНІ канали (info@, partners@, hr@ … або сторінка контактів).
Особисті email/телефони/профілі окремих людей відкидаються фільтром. Перед розсилкою перевіряй
контакти вручну та дотримуйся закону про захист персональних даних і правил антиспаму.
"""
import json
import re
from urllib.parse import urlparse

from .llm import MODEL, get_client, text_of

GENERIC_LOCALPARTS = {"info", "partners", "partner", "partnership", "partnerships", "sponsorship", "sponsors",
                      "pr", "marketing", "hr", "careers", "jobs", "office", "contact", "contacts", "hello",
                      "press", "media", "csr", "events", "team", "mail", "reception", "support", "business"}
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
SIZES = {"small", "medium", "large"}


def is_generic_business_email(email: str) -> bool:
    if not email or not EMAIL_RE.fullmatch(email.strip()):
        return False
    local = email.strip().split("@")[0].lower()
    return local.replace("-", "").replace("_", "").replace(".", "") in GENERIC_LOCALPARTS or local in GENERIC_LOCALPARTS


def _domain(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


def _http_url(url):
    return url if isinstance(url, str) and urlparse(url).scheme in ("http", "https") and urlparse(url).netloc else None


def clean_leads(raw, known_names=(), allowed_industries=()) -> list[dict]:
    """Валідація/нормалізація відповіді LLM або пошуку: дедуп, фільтр контактів, дефолти."""
    known, seen, out = {n.lower() for n in known_names}, set(), []
    for r in raw if isinstance(raw, list) else []:
        if not isinstance(r, dict) or not r.get("name"):
            continue
        name = str(r["name"]).strip()
        site = _http_url(r.get("website"))
        key = _domain(site) if site else name.lower()
        if name.lower() in known or key in seen:
            continue
        seen.add(key)
        email = (r.get("contact_email") or "").strip()
        industry = r.get("industry") if r.get("industry") in allowed_industries else None
        out.append(dict(
            name=name, website=site, description=str(r.get("description") or name)[:600],
            industry=industry, size=r.get("size") if r.get("size") in SIZES else "medium",
            hires_students=bool(r.get("hires_students", False)),
            evidence=str(r.get("evidence") or "")[:400], evidence_url=_http_url(r.get("evidence_url")),
            contact_email=email if is_generic_business_email(email) else None,
            contact_page=_http_url(r.get("contact_page")),
            sponsored_events=[str(x)[:120] for x in (r.get("sponsored_events") or []) if x]))
    return out


def _extract_json_list(text: str):
    text = re.sub(r"```(?:json)?", "", text)
    a, b = text.find("["), text.rfind("]")
    if a == -1 or b <= a:
        return []
    try:
        return json.loads(text[a:b + 1])
    except json.JSONDecodeError:
        return []


class ClaudeWebProspector:
    def __init__(self, client=None, max_searches=6):
        self.client, self.max_searches = client or get_client(), max_searches

    def find(self, event: dict, n=8, region="Україна", known_names=(), allowed_industries=(),
             allowed_domains=None) -> list[dict]:
        """allowed_domains — шукати ЛИШЕ на цих сайтах (напр. ["dou.ua", "ain.ua"]); None = весь інтернет."""
        if self.client is None:
            raise RuntimeError("Потрібен ANTHROPIC_API_KEY (та пакет anthropic) для пошуку через Claude.")
        prompt = f"""Знайди в інтернеті до {n} РЕАЛЬНИХ компаній (пріоритет: {region}), які могли б спонсорувати
студентський захід, і підготуй список для відділу фандрейзингу.

ЗАХІД: {event['description']} (тип: {event['type']}, аудиторія ≈{event['audience_size']}, потрібен бюджет ${event['budget_needed']}).

Шукай: (1) компанії, що вже спонсорували/партнерили схожі студентські заходи; (2) компанії, чия діяльність
і HR-бренд збігаються з темою. НЕ включай компанії зі списку: {', '.join(list(known_names)[:40]) or '—'}.

Контакти: ТІЛЬКИ публічні корпоративні — загальна адреса (info@, partners@, hr@, pr@ …) або URL сторінки
контактів/партнерств. НЕ шукай і НЕ повертай особисті email, телефони чи профілі окремих людей.
Якщо контакту не знайшов — null. Не вигадуй: усе має бути підтверджене знайденою сторінкою.

Поверни ЛИШЕ JSON-масив (без тексту навколо) об'єктів:
{{"name": str, "website": url, "description": "1–2 речення про компанію українською",
 "industry": одне з {sorted(allowed_industries) or 'будь-яка'} або null, "size": "small|medium|large",
 "hires_students": bool, "evidence": "чому підходить (факт + де знайдено)", "evidence_url": url,
 "contact_email": str|null, "contact_page": url|null,
 "sponsored_events": [назви студентських заходів, які компанія вже підтримувала, якщо знайдено]}}"""
        tool = {"type": "web_search_20250305", "name": "web_search", "max_uses": self.max_searches}
        if allowed_domains:
            tool["allowed_domains"] = list(allowed_domains)
        resp = self.client.messages.create(
            model=MODEL, max_tokens=4000, tools=[tool],
            messages=[{"role": "user", "content": prompt}])
        return clean_leads(_extract_json_list(text_of(resp)), known_names, allowed_industries)


class DdgsProspector:
    """Без ключа: сирі ліди з DuckDuckGo + загальні контакти зі сторінок. Якість нижча — перевіряй вручну."""
    UA = {"User-Agent": "Mozilla/5.0 (sponsor-prospector; student project)"}

    def find(self, event: dict, n=8, region="Україна", known_names=(), allowed_industries=(),
             allowed_domains=None) -> list[dict]:
        from ddgs import DDGS
        topics = ", ".join(event.get("topics", [])) or event["description"][:60]
        queries = [f"компанії спонсори студентських заходів {topics} {region}",
                   f"партнери спонсори хакатон студентський івент {region} {topics}",
                   f"корпоративна соціальна відповідальність підтримка студентів {topics} {region}"]
        if allowed_domains:
            queries = [f"site:{d} {q}" for d in allowed_domains for q in queries[:2]]
        raw, seen = [], set()
        with DDGS() as d:
            for q in queries:
                for hit in d.text(q, max_results=n) or []:
                    dom = _domain(hit.get("href", ""))
                    if dom and dom not in seen:
                        seen.add(dom)
                        email, page = self._contacts(hit["href"])
                        raw.append(dict(name=hit.get("title", dom).split("|")[0].split("—")[0].strip()[:80],
                                        website=hit["href"], description=hit.get("body", ""),
                                        evidence=f"знайдено за запитом «{q}»", evidence_url=hit["href"],
                                        contact_email=email, contact_page=page))
        return clean_leads(raw[: n * 2], known_names, allowed_industries)

    def _contacts(self, url):
        import requests
        try:
            html = requests.get(url, timeout=8, headers=self.UA).text[:300_000]
        except Exception:
            return None, None
        emails = [e for e in EMAIL_RE.findall(html) if is_generic_business_email(e)]
        m = re.search(r'href="([^"]*(?:contact|kontakt|партнер|partner)[^"]*)"', html, re.I)
        page = requests.compat.urljoin(url, m.group(1)) if m else None
        return (emails[0] if emails else None), page


def infer_industries(descriptions: list[str], matcher, companies: list[dict]) -> list[str]:
    """Індустрія за близькістю опису до центроїдів індустрій у базі (embeddings)."""
    inds = sorted({c["industry"] for c in companies})
    cents = {i: matcher.emb.encode([c["description"] for c in companies if c["industry"] == i]).mean(0) for i in inds}
    V = matcher.emb.encode(descriptions)
    return [max(inds, key=lambda i: float(cents[i] @ v)) for v in V]


def to_company_records(leads: list[dict], matcher, companies: list[dict], start=1) -> list[dict]:
    """Зовнішні ліди → записи у форматі внутрішніх компаній (для скорингу).
    Індустрія, якщо LLM не вказав, — за близькістю до центроїдів індустрій у базі."""
    if not leads:
        return []
    inds = infer_industries([L["description"] for L in leads], matcher, companies)
    out = []
    for k, (L, ind) in enumerate(zip(leads, inds), start):
        out.append(dict(id=f"x{k:03d}", name=L["name"], industry=L["industry"] or ind, size=L["size"],
                        employees={"small": 80, "medium": 500, "large": 3000}[L["size"]],
                        hires_students=L["hires_students"], past_sponsor_count=len(L.get("sponsored_events") or []),
                        interests=[], description=L["description"],
                        website=L["website"], contact_email=L["contact_email"], contact_page=L["contact_page"],
                        evidence=L["evidence"], evidence_url=L["evidence_url"], estimated=True))
    return out
