"""База партнерів, яка ПОПОВНЮЄТЬСЯ: усі знайдені на сайтах / в пошуку компанії + наявні партнери.

Зберігається у data/partners.json (звичайний JSON — можна відкрити й поправити руками).
Кожен запуск пошуку/краулера робить upsert: нові компанії додаються, наявні — доповнюються
(нові джерела, контакти, «де вже спонсорували»), але статус і нотатки, які поставила людина,
ніколи не перезаписуються автоматично.
"""
import csv
import io
import json
import os
import re
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

STATUSES = ["новий лід", "в роботі", "наявний партнер", "відмовив", "не підходить"]
EXCLUDE_FROM_MATCHING = ("відмовив", "не підходить")
FIELDS = ["id", "name", "status", "industry", "size", "hires_students", "website", "contact_email", "contact_page",
          "description", "evidence", "evidence_url", "sponsored_events", "sources", "times_seen",
          "first_seen", "last_seen", "notes"]


def _domain(url):
    if not url:
        return ""
    return urlparse(url).netloc.lower().removeprefix("www.")


def _norm_name(name: str) -> str:
    n = re.sub(r"[«»\"'“”„`]", "", name.lower())
    n = re.sub(r"\b(тов|пат|прат|ат|llc|ltd|inc|gmbh|group|груп|ukraine|україна)\b", " ", n)
    return re.sub(r"[^\w]+", "", n)


class PartnerRegistry:
    def __init__(self, path="data/partners.json"):
        self.path = Path(path)
        self.items: list[dict] = json.loads(self.path.read_text("utf-8")) if self.path.exists() and self.path.stat().st_size else []

    # ------------------------------------------------------------------ пошук запису
    def _find(self, name=None, website=None):
        dom, nn = _domain(website), _norm_name(name or "")
        for it in self.items:
            if dom and _domain(it.get("website")) == dom:
                return it
        for it in self.items:
            if nn and _norm_name(it["name"]) == nn:
                return it
        return None

    def get(self, pid):
        return next((it for it in self.items if it["id"] == pid), None)

    def _next_id(self):
        nums = [int(it["id"][1:]) for it in self.items if re.fullmatch(r"p\d+", it["id"])]
        return f"p{(max(nums) + 1 if nums else 1):04d}"

    # ------------------------------------------------------------------ поповнення
    def upsert(self, leads: list[dict], source: str, today=None) -> dict:
        """leads — у форматі prospector.clean_leads. Повертає {'added': [ids], 'updated': [ids]}."""
        today = today or date.today().isoformat()
        added, updated = [], []
        for L in leads:
            if not L.get("name"):
                continue
            it = self._find(L["name"], L.get("website"))
            src = dict(source=source, url=L.get("evidence_url"), date=today)
            if it is None:
                it = {f: None for f in FIELDS}
                it.update(id=self._next_id(), name=L["name"], status="новий лід", sponsored_events=[], sources=[],
                          times_seen=0, first_seen=today, notes="", size=L.get("size") or "medium",
                          hires_students=bool(L.get("hires_students", False)))
                self.items.append(it)
                added.append(it["id"])
            elif it["id"] not in added:
                updated.append(it["id"])
            # доповнюємо лише порожні поля — ручні правки не губляться
            for f in ("website", "industry", "contact_email", "contact_page", "description", "evidence", "evidence_url"):
                if L.get(f) and not it.get(f):
                    it[f] = L[f]
            if L.get("hires_students"):
                it["hires_students"] = True
            for ev in L.get("sponsored_events") or []:
                if ev not in it["sponsored_events"]:
                    it["sponsored_events"].append(ev)
            if not any(s["source"] == src["source"] and s["url"] == src["url"] for s in it["sources"]):
                it["sources"].append(src)
            it["times_seen"] = (it.get("times_seen") or 0) + 1
            it["last_seen"] = today
        return dict(added=added, updated=updated)

    def add_manual(self, name, website=None, status="наявний партнер", industry=None, notes="", contact_email=None,
                   description=None):
        res = self.upsert([dict(name=name, website=website or None, industry=industry or None,
                                contact_email=contact_email or None, description=description or None)], source="вручну")
        pid = (res["added"] or res["updated"])[0]
        self.update(pid, status=status, notes=notes or self.get(pid).get("notes", ""))
        return pid

    def update(self, pid, **fields):
        it = self.get(pid)
        if it is None:
            raise KeyError(pid)
        if "status" in fields and fields["status"] not in STATUSES:
            raise ValueError(f"Невідомий статус: {fields['status']}")
        it.update({k: v for k, v in fields.items() if k in FIELDS and k != "id"})
        return it

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.items, ensure_ascii=False, indent=2), "utf-8")
        os.replace(tmp, self.path)  # атомарний запис: файл не зіпсується, якщо процес обірветься

    # ------------------------------------------------------------------ вивантаження
    def records(self, statuses=None):
        return [it for it in self.items if statuses is None or it["status"] in statuses]

    def to_frame(self):
        import pandas as pd
        rows = [{**it, "sponsored_events": "; ".join(it.get("sponsored_events") or []),
                 "sources": len(it.get("sources") or [])} for it in self.items]
        return pd.DataFrame(rows, columns=FIELDS)

    def to_csv(self) -> str:
        buf = io.StringIO()
        self.to_frame().to_csv(buf, index=False)
        return buf.getvalue()

    def counts(self):
        return {s: sum(it["status"] == s for it in self.items) for s in STATUSES}

    def to_company_records(self, matcher, companies) -> list[dict]:
        """Записи бази → формат компаній для скорингу (без «відмовив» / «не підходить»).
        past_sponsor_count = на скількох знайдених заходах компанія вже була партнером — реальний сигнал для XGBoost."""
        from .prospector import infer_industries
        recs = [it for it in self.items if it["status"] not in EXCLUDE_FROM_MATCHING]
        if not recs:
            return []
        descs = [it.get("description") or it.get("evidence") or it["name"] for it in recs]
        inds = infer_industries(descs, matcher, companies)
        size = lambda s: s if s in ("small", "medium", "large") else "medium"
        return [dict(id=it["id"], name=it["name"], industry=it.get("industry") or ind, size=size(it.get("size")),
                     employees={"small": 80, "medium": 500, "large": 3000}[size(it.get("size"))],
                     hires_students=bool(it.get("hires_students")),
                     past_sponsor_count=len(it.get("sponsored_events") or []) + (1 if it["status"] == "наявний партнер" else 0),
                     interests=[], description=d, website=it.get("website"), contact_email=it.get("contact_email"),
                     contact_page=it.get("contact_page"), evidence=it.get("evidence"), evidence_url=it.get("evidence_url"),
                     status=it["status"], estimated=True)
                for it, d, ind in zip(recs, descs, inds)]
