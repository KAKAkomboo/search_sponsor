"""Краулер ЗАДАНИХ сайтів: звідки брати партнерів для бази.

Конфіг — data/sources.json:
  • partner_pages — сторінки «Партнери / Спонсори» студентських заходів (хакатони, EBEC, ярмарки вакансій,
    анонси на DOU). Компанії звідти вже спонсорують студентські івенти → найсильніший сигнал.
  • site_search   — пошук ЛИШЕ на вказаних сайтах (site:dou.ua …): знайдені статті/анонси теж розбираються
    як сторінки партнерів, а профілі компаній (dou.ua/companies/…) стають лідами напряму.

Як витягуються компанії зі сторінки:
  1) посилання на зовнішні сайти в блоці партнерів (class/id з «partner/sponsor», заголовок «Партнери» тощо) —
     типова сітка логотипів; назва = alt логотипа / текст посилання / домен;
  2) текст: речення з «партнери:», «за підтримки», «у партнерстві з», «спонсор» → список назв;
     якщо є ANTHROPIC_API_KEY — назви витягує Claude (точніше), інакше евристика;
  3) збагачення: головна сторінка компанії → опис (meta description), загальний email (info@, partners@…),
     сторінка контактів.

Етикет: власний User-Agent, robots.txt, пауза між запитами до одного домену, ліміт розміру сторінки.
Зберігаються лише корпоративні контакти (див. prospector.is_generic_business_email).
"""
import json
import re
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

from .prospector import EMAIL_RE, _extract_json_list, clean_leads, is_generic_business_email

UA = "Mozilla/5.0 (compatible; SponsorMatcherBot/1.0; student project)"
KW = re.compile(r"partner|sponsor|партнер|спонсор|при\s+підтримці|за\s+підтримки|supported\s+by|"
                r"у\s+партнерстві|разом\s+[зі]\s|організован\w*\s+.*\s+(?:разом|спільно)", re.I)
ZONE_ATTR = re.compile(r"partner|sponsor|партнер|спонсор|logos?\b|clients", re.I)
SKIP_DOMAINS = {"facebook.com", "instagram.com", "t.me", "telegram.me", "linkedin.com", "youtube.com", "youtu.be",
                "twitter.com", "x.com", "tiktok.com", "google.com", "goo.gl", "forms.gle", "apple.com", "wikipedia.org",
                "play.google.com", "apps.apple.com", "maps.google.com", "bit.ly", "discord.gg", "discord.com",
                "github.com", "medium.com", "eventbrite.com", "zoom.us", "wa.me", "viber.com", "gstatic.com",
                "googleapis.com", "cloudflare.com", "doubleclick.net", "w3.org", "schema.org", "wordpress.org"}
BAD_NAME = re.compile(r"^(logo|лого|partner|партнер|sponsor|спонсор|детальніше|more|read more|link|посилання|"
                      r"сайт|website|image|img|banner|click|here|тут|\W*)$", re.I)
NOT_COMPANY = re.compile(r"університет|university|інститут|institute|академі|academy|адміністрац|administration|"
                         r"міністерств|ministry|рада\b|council|студент|student|профспіл|trade union|комітет|committee|"
                         r"кафедр|факультет|faculty|школ|school|ліцей|best\b|ми\b|we\b|наш|our\b", re.I)
SECOND_LEVEL = {"com.ua", "org.ua", "net.ua", "kiev.ua", "kyiv.ua", "lviv.ua", "co.uk", "com.pl", "in.ua", "edu.ua", "gov.ua"}


def site_root(url):
    p = urlparse(url)
    return f"{p.scheme}://{p.netloc}/"


def base_domain(url_or_host: str) -> str:
    host = urlparse(url_or_host).netloc if "//" in url_or_host else url_or_host
    host = host.lower().split(":")[0].removeprefix("www.")
    parts = host.split(".")
    n = 3 if ".".join(parts[-2:]) in SECOND_LEVEL else 2
    return ".".join(parts[-n:])


def _skip(dom):
    return any(dom == d or dom.endswith("." + d) for d in SKIP_DOMAINS)


def name_from_domain(url):
    d = base_domain(url).split(".")[0]
    return d.replace("-", " ").title()


# ---------------------------------------------------------------------------- завантаження сторінок
class Fetcher:
    """HTTP з robots.txt, паузою на домен і лімітом розміру. `get` можна підмінити (тести/кеш)."""

    def __init__(self, delay=1.0, timeout=10, max_bytes=600_000, respect_robots=True, get=None):
        self.delay, self.timeout, self.max_bytes, self.respect_robots = delay, timeout, max_bytes, respect_robots
        self._get, self._last, self._robots = get, {}, {}
        self.log: list[str] = []

    def _raw(self, url):
        if self._get:
            return self._get(url)
        import requests
        r = requests.get(url, timeout=self.timeout, headers={"User-Agent": UA}, stream=True)
        if r.status_code != 200 or "html" not in r.headers.get("content-type", "html") and not url.endswith("robots.txt"):
            return None
        body = r.raw.read(self.max_bytes, decode_content=True)
        return body.decode(r.encoding or "utf-8", errors="replace")

    def allowed(self, url):
        if not self.respect_robots:
            return True
        root = site_root(url)
        if root not in self._robots:
            rp = RobotFileParser()
            try:
                txt = self._raw(root + "robots.txt")
            except Exception:
                txt = None
            rp.parse((txt or "").splitlines())
            self._robots[root] = rp
        return self._robots[root].can_fetch(UA, url)

    def get(self, url):
        if not url or urlparse(url).scheme not in ("http", "https"):
            return None
        try:
            if not self.allowed(url):
                self.log.append(f"robots.txt забороняє: {url}")
                return None
            dom = urlparse(url).netloc
            wait = self.delay - (time.time() - self._last.get(dom, 0))
            if wait > 0 and not self._get:
                time.sleep(wait)
            self._last[dom] = time.time()
            html = self._raw(url)
            return html[: self.max_bytes] if html else None
        except Exception as e:
            self.log.append(f"{type(e).__name__} на {url}")
            return None


# ---------------------------------------------------------------------------- розбір HTML
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}


class _Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title, self.meta, self.links, self.blocks, self.emails = "", {}, [], [], []
        self._stack, self._skip, self._a, self._head, self._head_zone, self._buf = [], 0, None, None, False, []

    def _zone(self):
        return self._head_zone or any(z for _, z in self._stack)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("script", "style", "noscript", "svg"):
            self._skip += 1
        if tag == "meta":
            k = (a.get("name") or a.get("property") or "").lower()
            if k in ("description", "og:description", "og:site_name", "og:title") and a.get("content"):
                self.meta[k] = a["content"].strip()
        if tag == "a" and a.get("href"):
            if a["href"].lower().startswith("mailto:"):
                self.emails.append(a["href"][7:].split("?")[0])
            self._a = dict(href=a["href"], text="", alt=a.get("title") or a.get("aria-label") or "", zone=self._zone())
        if tag == "img" and self._a is not None:
            self._a["alt"] = self._a["alt"] or a.get("alt") or a.get("title") or ""
            self._a["img"] = True
        if tag in HEADINGS:
            self._head = []
        if tag in ("p", "li", "div", "td", "section", "br") + tuple(HEADINGS):
            self._flush()
        if tag not in VOID:
            self._stack.append((tag, bool(ZONE_ATTR.search(" ".join([a.get("class") or "", a.get("id") or ""])))))

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg"):
            self._skip = max(0, self._skip - 1)
        if tag == "a" and self._a is not None:
            self.links.append(self._a)
            self._a = None
        if tag in HEADINGS and self._head is not None:
            self._head_zone = bool(KW.search(" ".join(self._head)))
            self._head = None
        if tag == "title":
            self.title = self.title.strip()
        if any(t == tag for t, _ in self._stack):
            while self._stack and self._stack.pop()[0] != tag:
                pass
        if tag in ("p", "li", "div", "td", "section") + tuple(HEADINGS):
            self._flush()

    def handle_data(self, data):
        if self._skip:
            return
        if self._stack and self._stack[-1][0] == "title":
            self.title += data
        if self._a is not None:
            self._a["text"] += data
        if self._head is not None:
            self._head.append(data)
        self._buf.append(data)

    def _flush(self):
        t = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        if t:
            self.blocks.append(t)
        self._buf = []

    def close(self):
        super().close()
        self._flush()


def parse(html):
    p = _Page()
    p.feed(html or "")
    p.close()
    p.text = "\n".join(p.blocks)
    return p


# ---------------------------------------------------------------------------- витяг компаній
def _clean_name(s):
    s = re.sub(r"\s+", " ", s or "").strip(" \t-–—:;,.()[]")
    s = re.sub(r"^(логотип|logo|лого)\s*[:\-–]?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*(logo|лого(тип)?)$", "", s, flags=re.I)
    return s.strip(" \"'«»“”")


def link_candidates(page, page_url):
    """Зовнішні посилання з блоку партнерів (або логотипи-посилання, якщо блоку не знайдено)."""
    own = base_domain(page_url)
    seen, zone, logos = set(), [], []
    for L in page.links:
        url = urljoin(page_url, L["href"])
        if urlparse(url).scheme not in ("http", "https"):
            continue
        dom = base_domain(url)
        if dom == own or _skip(dom) or dom in seen:
            continue
        name = _clean_name(L["alt"]) or _clean_name(L["text"])
        if not name or BAD_NAME.match(name) or len(name) > 60:
            name = name_from_domain(url)
        item = dict(name=name, website=site_root(url))
        (zone if L["zone"] else logos if L.get("img") else []).append(item)
        seen.add(dom)
    return zone or logos


TRIGGER = re.compile(r"(?:партнер\w*|спонсор\w*|partners?|sponsors?|за\s+підтримки|за\s+підтримкою|при\s+підтримці|"
                     r"supported\s+by|у\s+партнерстві\s+з|in\s+partnership\s+with|разом\s+(?:з|із|зі)|"
                     r"спільно\s+з)\s*(?:[:—–-]|є)?\s*", re.I)
SPLIT = re.compile(r"\s*(?:,|;|\s+та\s+|\s+і\s+|\s+й\s+|\s+and\s+|\s*&\s*|\s+а\s+також\s+)\s*", re.I)


def text_candidates(text, max_words=5):
    """Евристика без LLM: «…партнери: Honda, Diacom Group, Carlsberg Ukraine…» → назви."""
    out, seen = [], set()
    for sent in re.split(r"(?<=[.!?])\s+|\n", text):
        ms = list(TRIGGER.finditer(sent))
        if not ms:
            continue
        tail = re.split(r"[.!?](?:\s|$)|\s—\s|\(", sent[ms[-1].end():])[0]   # після ОСТАННЬОГО тригера
        for part in SPLIT.split(tail):
            n = _clean_name(re.sub(r"^(?:компанією|компаніями|компанії|компанія|companies|company|the)\s+", "", part, flags=re.I))
            words = n.split()
            if not (1 <= len(words) <= max_words) or BAD_NAME.match(n) or NOT_COMPANY.search(n):
                continue
            if not (n[0].isupper() or n[0].isdigit() or re.match(r"[A-Z]", n)):
                continue
            if sum(w[0].isupper() or not w[0].isalpha() for w in words) < max(1, len(words) - 1):
                continue  # фраза зі звичайних слів, а не назва
            if n.lower() not in seen:
                seen.add(n.lower())
                out.append(dict(name=n, website=None, context=sent.strip()[:300]))
    return out


def llm_candidates(text, client, source_name):
    """Claude витягує назви компаній-партнерів з тексту сторінки (без веб-пошуку — дешево)."""
    from .llm import MODEL, text_of
    prompt = f"""Нижче — текст сторінки студентського заходу «{source_name}». Випиши КОМПАНІЇ (бізнес), які згадані як
партнери, спонсори, співорганізатори чи учасники-роботодавці. НЕ включай університети, державні органи,
студентські організації, медіа-партнерів без бізнес-діяльності та окремих людей. Нічого не вигадуй.
Поверни ЛИШЕ JSON-масив: [{{"name": str, "website": url|null, "role": "спонсор|партнер|роботодавець"}}]

ТЕКСТ:
{text[:12000]}"""
    resp = client.messages.create(model=MODEL, max_tokens=1500, messages=[{"role": "user", "content": prompt}])
    out = []
    for r in _extract_json_list(text_of(resp)):
        if isinstance(r, dict) and r.get("name"):
            out.append(dict(name=_clean_name(str(r["name"])), website=r.get("website"), context=r.get("role") or ""))
    return out


def enrich(fetcher, lead):
    """Головна сторінка компанії → опис, загальний email, сторінка контактів."""
    if not lead.get("website"):
        return lead
    html = fetcher.get(lead["website"])
    if not html:
        return lead
    p = parse(html)
    desc = p.meta.get("description") or p.meta.get("og:description")
    if desc and len(desc) > 20:
        lead["description"] = desc[:600]
    site_name = p.meta.get("og:site_name")
    if site_name and len(site_name) <= 60 and lead["name"] == name_from_domain(lead["website"]):
        lead["name"] = site_name
    emails = [e for e in p.emails + EMAIL_RE.findall(p.text) if is_generic_business_email(e)
              and base_domain(e.split("@")[1]) == base_domain(lead["website"])]
    if emails:
        lead["contact_email"] = emails[0]
    for L in p.links:
        if re.search(r"contact|kontakt|контакт|partner|партнер|sponsor|співпрац", L["href"] + " " + L["text"], re.I):
            url = urljoin(lead["website"], L["href"])
            if base_domain(url) == base_domain(lead["website"]):
                lead["contact_page"] = url
                break
    if re.search(r"вакансі|кар'?єр|careers|internship|стажуван", p.text, re.I):
        lead["hires_students"] = True
    return lead


def extract_partners(fetcher, url, source_name=None, client=None, enrich_limit=15, html=None):
    """Одна сторінка заходу → список лідів (формат clean_leads) з sponsored_events=[назва заходу]."""
    html = html or fetcher.get(url)
    if not html:
        return []
    page = parse(html)
    source_name = source_name or page.meta.get("og:title") or page.title or url
    cands = link_candidates(page, url)
    zone_text = "\n".join(b for b in page.blocks if KW.search(b))
    try:
        txt = llm_candidates(page.text, client, source_name) if client else text_candidates(zone_text)
    except Exception as e:
        fetcher.log.append(f"LLM-витяг не вдався ({type(e).__name__}), беру евристику")
        txt = text_candidates(zone_text)
    names = {c["name"].lower() for c in cands}
    cands += [c for c in txt if c["name"].lower() not in names]
    leads = []
    for i, c in enumerate(cands):
        lead = dict(name=c["name"], website=c.get("website"), sponsored_events=[source_name],
                    description=f"Партнер/спонсор заходу «{source_name}». {c.get('context', '')}".strip(),
                    evidence=f"Згадана як партнер на сторінці «{source_name}»", evidence_url=url)
        leads.append(enrich(fetcher, lead) if i < enrich_limit else lead)
    return clean_leads(leads)


# ---------------------------------------------------------------------------- конфіг і запуск
DEFAULT_SOURCES = {
    "partner_pages": [],
    "site_search": {"enabled": False, "domains": [], "queries": [], "results_per_query": 5,
                    "company_profile_patterns": ["dou.ua/companies/"]},
}


def load_sources(path="data/sources.json"):
    p = Path(path)
    cfg = json.loads(p.read_text("utf-8")) if p.exists() else {}
    out = json.loads(json.dumps(DEFAULT_SOURCES))
    out.update({k: v for k, v in cfg.items() if k != "site_search"})
    out["site_search"].update(cfg.get("site_search", {}))
    return out


def save_sources(cfg, path="data/sources.json"):
    Path(path).write_text(json.dumps(cfg, ensure_ascii=False, indent=2), "utf-8")


def _ddgs_search(query, n):
    from ddgs import DDGS
    with DDGS() as d:
        return [dict(url=h.get("href"), title=h.get("title", "")) for h in d.text(query, max_results=n) or []]


def run_site_search(cfg, fetcher, topics="", searcher=None, client=None, max_pages=20):
    """site:домен + запит → сторінки → партнери; профілі компаній → ліди напряму."""
    ss = cfg["site_search"]
    searcher = searcher or _ddgs_search
    leads, done = [], set()
    for dom in ss.get("domains", []):
        for q in ss.get("queries", []):
            query = f"site:{dom} " + q.format(topics=topics).strip()
            try:
                hits = searcher(query, ss.get("results_per_query", 5))
            except ImportError:
                fetcher.log.append("Пошук по сайтах вимкнено: встанови пакет ddgs (pip install ddgs)")
                return leads
            except Exception as e:
                fetcher.log.append(f"Пошук «{query}» не вдався: {type(e).__name__}")
                continue
            for h in hits:
                url = h.get("url")
                if not url or url in done or len(done) >= max_pages:
                    continue
                done.add(url)
                if any(p in url for p in ss.get("company_profile_patterns", [])):
                    name = _clean_name(re.split(r"\s[|—–-]\s", h.get("title") or "")[0]) or name_from_domain(url)
                    leads += clean_leads([dict(name=name, website=None, contact_page=url, evidence_url=url,
                                               description=f"Профіль компанії на {dom}: {h.get('title', '')}",
                                               evidence=f"Знайдено пошуком «{query}»")])
                else:
                    leads += extract_partners(fetcher, url, h.get("title"), client=client)
    return leads


def run_sources(cfg, fetcher=None, client=None, topics="", searcher=None, progress=None):
    """Обходить усі увімкнені джерела. Повертає [(назва_джерела, [ліди])]."""
    fetcher = fetcher or Fetcher()
    pages = [s for s in cfg.get("partner_pages", []) if s.get("enabled", True) and s.get("url")]
    out = []
    for i, s in enumerate(pages):
        if progress:
            progress(i / max(1, len(pages) + 1), f"Сторінка {i + 1}/{len(pages)}: {s.get('name') or s['url']}")
        out.append((s.get("name") or s["url"], extract_partners(fetcher, s["url"], s.get("name"), client=client)))
    if cfg["site_search"].get("enabled"):
        if progress:
            progress(len(pages) / (len(pages) + 1), "Пошук по заданих сайтах…")
        out.append(("пошук по сайтах", run_site_search(cfg, fetcher, topics, searcher, client)))
    return out


def update_registry(registry, cfg, fetcher=None, client=None, topics="", searcher=None, progress=None):
    """Краулінг → upsert у базу → збереження. Повертає звіт для UI/CLI."""
    fetcher = fetcher or Fetcher()
    report = []
    for src, leads in run_sources(cfg, fetcher, client, topics, searcher, progress):
        r = registry.upsert(leads, source=src)
        report.append(dict(джерело=src, знайдено=len(leads), нових=len(r["added"]), оновлено=len(r["updated"])))
    registry.save()
    return report, fetcher.log
