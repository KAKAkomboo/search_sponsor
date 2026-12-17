"""Поповнення бази партнерів з заданих сайтів (можна ставити в планувальник задач раз на тиждень).

Запуск з кореня:
  python -m scripts.update_partners                         # сторінки з data/sources.json + пошук по сайтах
  python -m scripts.update_partners --topics "AI, кібербезпека" --web claude --event "Хакатон з AI, 300 студентів"
  python -m scripts.update_partners --no-site-search --llm  # лише сторінки, назви витягує Claude

Windows Task Scheduler (щопонеділка): дія «python», аргументи «-m scripts.update_partners», робоча папка — корінь проєкту.
"""
import argparse

from src.llm import get_client
from src.registry import PartnerRegistry
from src.sources import Fetcher, load_sources, update_registry

ap = argparse.ArgumentParser()
ap.add_argument("--sources", default="data/sources.json")
ap.add_argument("--registry", default="data/partners.json")
ap.add_argument("--topics", default="", help="підставляється у {topics} запитів пошуку по сайтах")
ap.add_argument("--no-site-search", action="store_true")
ap.add_argument("--llm", action="store_true", help="витягувати назви компаній зі сторінок через Claude")
ap.add_argument("--web", choices=["none", "claude", "ddgs"], default="none",
                help="додатково: вільний веб-пошук під конкретний івент (див. --event)")
ap.add_argument("--event", default="", help="опис івента для --web")
ap.add_argument("--delay", type=float, default=1.0, help="пауза між запитами до одного сайту, с")
a = ap.parse_args()

cfg = load_sources(a.sources)
if a.no_site_search:
    cfg["site_search"]["enabled"] = False
reg = PartnerRegistry(a.registry)
before = len(reg.items)
client = get_client() if a.llm or a.web == "claude" else None
if a.llm and client is None:
    print("⚠ Немає ANTHROPIC_API_KEY — назви витягуються евристикою")

report, log = update_registry(reg, cfg, Fetcher(delay=a.delay), client=client if a.llm else None, topics=a.topics,
                              progress=lambda f, msg: print(f"[{f:4.0%}] {msg}"))

if a.web != "none":
    from src.prospector import ClaudeWebProspector, DdgsProspector
    event = dict(description=a.event or a.topics or "студентський захід", type="conference", audience_size=200,
                 budget_needed=5000, topics=[t.strip() for t in a.topics.split(",") if t.strip()])
    prosp = ClaudeWebProspector(client) if a.web == "claude" else DdgsProspector()
    leads = prosp.find(event, n=10, known_names=[it["name"] for it in reg.items],
                       allowed_domains=cfg["site_search"]["domains"] or None if cfg["site_search"].get("enabled") else None)
    r = reg.upsert(leads, source=f"веб-пошук ({a.web})")
    reg.save()
    report.append(dict(джерело=f"веб-пошук ({a.web})", знайдено=len(leads), нових=len(r["added"]), оновлено=len(r["updated"])))

print("\n=== Звіт ===")
for r in report:
    print(f"  {r['джерело'][:50]:50s} знайдено {r['знайдено']:3d} · нових {r['нових']:3d} · оновлено {r['оновлено']:3d}")
print(f"\nУ базі: {before} → {len(reg.items)} компаній ({a.registry})")
print("За статусами:", reg.counts())
for line in log[-15:]:
    print("  ⚠", line)
