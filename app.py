"""Streamlit-демо.  Запуск:  streamlit run app.py"""
import os

import pandas as pd
import streamlit as st

from src.agent import generate_letter
from src.llm import get_client
from src.optimizer import PACKAGES, optimize_packages
from src.pipeline import SponsorSystem
from src.prospector import ClaudeWebProspector, DdgsProspector
from src.registry import STATUSES, PartnerRegistry
from src.sources import Fetcher, load_sources, save_sources, update_registry

REGISTRY_PATH, SOURCES_PATH = "data/partners.json", "data/sources.json"

st.set_page_config(page_title="Sponsor Matcher", page_icon="🤝", layout="wide")
st.title("🤝 Smart Sponsor/Partner Matcher")
st.caption("NLP embeddings · GraphSAGE · XGBoost · MILP-оптимізація пакетів · LLM-листи · пошук нових партнерів")


@st.cache_resource(show_spinner="Навчаю моделі (embeddings → граф → GNN → XGBoost)…")
def load_system(data_dir, backend):
    return SponsorSystem(data_dir, backend).fit()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    section = st.radio("Розділ", ["🔎 Підбір спонсорів", "🗂 База партнерів"], horizontal=True)
    st.header("⚙️ Налаштування")
    data_dir = st.text_input("Папка з даними", "data/synthetic")
    backend = st.selectbox("Embeddings", ["auto", "tfidf", "st"], help="auto = sentence-transformers, якщо встановлено")
    have_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    st.write("Claude API:", "✅ ключ знайдено" if have_key else "❌ немає ANTHROPIC_API_KEY (листи — шаблоном)")
    st.subheader("Команда FR")
    max_outreach = st.slider("Макс. звернень", 3, 30, 10)
    gold_slots = st.slider("Слотів Gold", 0, 5, 2)
    silver_slots = st.slider("Слотів Silver", 0, 10, 4)
    max_per_ind = st.slider("Макс. з однієї індустрії", 1, 6, 3)
    st.subheader("🌐 Пошук в інтернеті")
    web_on = st.checkbox("Шукати додаткових партнерів", value=False)
    web_backend = st.radio("Бекенд", ["Claude + web_search", "DuckDuckGo (без ключа)"], disabled=not web_on)
    n_web = st.slider("Скільки шукати", 3, 15, 8, disabled=not web_on)
    only_sites = st.checkbox("Лише по сайтах із data/sources.json", value=False, disabled=not web_on,
                             help="Пошук обмежується доменами зі списку (dou.ua, ain.ua …)")
    st.subheader("🗂 База партнерів")
    use_registry = st.checkbox("Враховувати базу партнерів у рейтингу", value=True)

S = load_system(data_dir, backend)
REG = PartnerRegistry(REGISTRY_PATH)
st.sidebar.caption(f"Embeddings: {S.matcher.emb.backend} · компаній: {len(S.companies)} · івентів: {len(S.events)} · "
                   f"у базі партнерів: {len(REG.items)}")


# ------------------------------------------------------------------ розділ «База партнерів»
def registry_page():
    st.subheader("🗂 База потенційних і наявних партнерів")
    st.caption("Поповнюється автоматично з заданих сайтів і з веб-пошуку. Статус і нотатки — ваші, автоматика їх не змінює.")
    cnt = REG.counts()
    m = st.columns(len(cnt) + 1)
    m[0].metric("Усього", len(REG.items))
    for col, (k, v) in zip(m[1:], cnt.items()):
        col.metric(k, v)

    cfg = load_sources(SOURCES_PATH)
    with st.expander("🌐 Джерела: які сайти обходити", expanded=not REG.items):
        st.write("**Сторінки партнерів заходів** — хакатони, EBEC, ярмарки вакансій, анонси на DOU тощо. "
                 "Компанії звідти вже спонсорують студентські івенти.")
        pages = pd.DataFrame(cfg["partner_pages"] or [{"name": "", "url": "", "enabled": True}],
                             columns=["name", "url", "enabled"])
        pages = st.data_editor(pages, num_rows="dynamic", hide_index=True, width="stretch", key="src_pages",
                               column_config={"name": "Назва заходу", "url": st.column_config.LinkColumn("URL"),
                                              "enabled": st.column_config.CheckboxColumn("увімк.", default=True)})
        ss = cfg["site_search"]
        ss_on = st.checkbox("Пошук по сайтах (site:домен + запит)", value=ss.get("enabled", False))
        doms = st.text_input("Домени через кому", ", ".join(ss.get("domains", [])))
        qs = st.text_area("Запити (по одному в рядку; {topics} підставиться)", "\n".join(ss.get("queries", [])), height=90)
        if st.button("💾 Зберегти джерела"):
            cfg["partner_pages"] = [dict(name=r["name"] or r["url"], url=r["url"].strip(), enabled=bool(r["enabled"]))
                                    for r in pages.fillna("").to_dict("records") if str(r["url"]).startswith("http")]
            cfg["site_search"].update(enabled=ss_on, domains=[d.strip() for d in doms.split(",") if d.strip()],
                                      queries=[q.strip() for q in qs.splitlines() if q.strip()])
            save_sources(cfg, SOURCES_PATH)
            st.success("Збережено.")

    c1, c2, c3 = st.columns([1.2, 1, 1])
    topics = c1.text_input("Теми для пошуку по сайтах", "AI, кібербезпека")
    use_llm = c2.checkbox("Витягувати назви через Claude", value=bool(os.environ.get("ANTHROPIC_API_KEY")),
                          help="Без ключа — евристика: логотипи-посилання + речення «партнери: …»")
    if c3.button("🔄 Оновити базу з джерел", type="primary"):
        bar = st.progress(0.0, "Починаю…")
        rep, log = update_registry(REG, load_sources(SOURCES_PATH), Fetcher(), client=get_client() if use_llm else None,
                                   topics=topics, progress=lambda f, msg: bar.progress(min(f, 1.0), msg))
        bar.progress(1.0, "Готово")
        st.session_state["crawl_report"] = (rep, log)
    if "crawl_report" in st.session_state:
        rep, log = st.session_state["crawl_report"]
        st.dataframe(pd.DataFrame(rep), hide_index=True, width="stretch")
        if log:
            with st.expander(f"Попередження ({len(log)})"):
                st.text("\n".join(log[-50:]))

    with st.expander("➕ Додати компанію вручну (наприклад, наявного партнера)"):
        with st.form("add_partner", clear_on_submit=True):
            a1, a2 = st.columns(2)
            nm, site = a1.text_input("Назва*"), a2.text_input("Сайт")
            stt = a1.selectbox("Статус", STATUSES, index=STATUSES.index("наявний партнер"))
            ind = a2.selectbox("Індустрія", ["(визначити автоматично)"] + S.builder.industries)
            em, nt = a1.text_input("Загальний email (info@, partners@…)"), a2.text_input("Нотатки")
            ds = st.text_area("Опис (чим займається)", height=70)
            if st.form_submit_button("Додати") and nm.strip():
                REG.add_manual(nm.strip(), site.strip() or None, stt, None if ind.startswith("(") else ind, nt,
                               em.strip() or None, ds.strip() or None)
                REG.save()
                st.success(f"Додано: {nm}")
                st.rerun()

    if not REG.items:
        st.info("База порожня. Перевір джерела вище й натисни «Оновити базу з джерел» або додай компанію вручну.")
        return
    df = REG.to_frame()
    flt = st.multiselect("Показати статуси", STATUSES, default=[s for s in STATUSES if s != "не підходить"])
    q = st.text_input("Пошук за назвою", "")
    view = df[df.status.isin(flt) & df.name.str.contains(q, case=False, regex=False)]
    cols = ["id", "name", "status", "notes", "industry", "website", "contact_email", "contact_page", "sponsored_events",
            "times_seen", "first_seen", "last_seen", "evidence_url"]
    ed = st.data_editor(view[cols], hide_index=True, width="stretch", key="reg_editor",
                        disabled=[c for c in cols if c not in ("status", "notes")],
                        column_config={"status": st.column_config.SelectboxColumn("статус", options=STATUSES, required=True),
                                       "notes": st.column_config.TextColumn("нотатки"),
                                       "website": st.column_config.LinkColumn("сайт"),
                                       "contact_page": st.column_config.LinkColumn("контакти"),
                                       "evidence_url": st.column_config.LinkColumn("джерело"),
                                       "sponsored_events": "де вже був партнером", "times_seen": "знайдено разів"})
    b1, b2 = st.columns(2)
    if b1.button("💾 Зберегти статуси й нотатки"):
        for r in ed.to_dict("records"):
            REG.update(r["id"], status=r["status"], notes=r["notes"] or "")
        REG.save()
        st.success("Збережено.")
    b2.download_button("⬇️ Експорт CSV", REG.to_csv().encode("utf-8-sig"), "partners.csv", "text/csv")
    st.caption("Контакти — лише публічні корпоративні. Перед зверненням перевір дані вручну.")


if section.startswith("🗂"):
    registry_page()
    st.stop()

# ------------------------------------------------------------------ форма івента
c1, c2 = st.columns([2, 1])
with c1:
    name = st.text_input("Назва івента", "Hack KPI 2026")
    desc = st.text_area("Опис (тематика, аудиторія, місто)", height=110,
                        value="Хакатон для студентів зі штучного інтелекту та кібербезпеки, 300 учасників, Київ")
with c2:
    etype = st.selectbox("Тип", ["hackathon", "career_fair", "conference", "case_solving", "sports", "cultural", "charity"])
    audience = st.number_input("Аудиторія", 20, 5000, 300, 10)
    budget = st.number_input("Потрібний бюджет, USD", 300, 100000, 8000, 500)

auto_topics = S.builder.infer_topics(desc, k=2)
topics = st.multiselect("Теми (визначено автоматично — можна змінити)", S.builder.topics, default=auto_topics)

if st.button("🔎 Підібрати спонсорів", type="primary"):
    event = dict(id="NEW", name=name, description=desc, type=etype, audience_size=int(audience),
                 budget_needed=int(budget), topics=topics or auto_topics)
    ext, ext_err = [], None
    if web_on:
        try:
            with st.spinner("Шукаю компанії в інтернеті…"):
                prosp = ClaudeWebProspector() if web_backend.startswith("Claude") else DdgsProspector()
                doms = load_sources(SOURCES_PATH)["site_search"].get("domains") if only_sites else None
                leads = prosp.find(event, n=n_web, known_names=[c["name"] for c in S.companies] + [it["name"] for it in REG.items],
                                   allowed_industries=S.builder.industries, allowed_domains=doms or None)
                res = REG.upsert(leads, source=f"веб-пошук: {name}")   # усе знайдене — у базу
                REG.save()
                new_ids = set(res["added"] + res["updated"])
        except Exception as e:
            ext_err = f"{type(e).__name__}: {e}"
            new_ids = set()
    else:
        new_ids = set()
    all_recs = REG.to_company_records(S.matcher, S.companies)
    ext = [x for x in all_recs if use_registry or x["id"] in new_ids]
    R = S.recommend(event, external=ext)
    top = R.head(40)
    plan, summ = optimize_packages(top, top.p.values, budget, max_outreach, gold_slots, silver_slots, max_per_ind)
    st.session_state.update(event=event, R=R, plan=plan, summ=summ, ext=[x for x in ext if x["id"] in new_ids],
                            ext_all=ext, ext_err=ext_err, letters={})

if "R" not in st.session_state:
    st.info("Заповни дані про івент і натисни «Підібрати спонсорів».")
    st.stop()

event, R, plan, summ, ext = (st.session_state[k] for k in ("event", "R", "plan", "summ", "ext"))
ext_by_id = {x["id"]: x for x in st.session_state.get("ext_all", ext)}
t1, t2, t3, t4, t5 = st.tabs(["📊 Рейтинг", "📦 План пакетів", "🌐 Знайдено в інтернеті", "✉️ Листи", "🧪 Якість моделей"])

with t1:
    st.write(f"Теми івента: **{', '.join(event['topics'])}**")
    src_f = st.multiselect("Джерело", sorted(R.source.unique()), default=sorted(R.source.unique()))
    show = R[R.source.isin(src_f)].head(25).copy()
    show["non_obvious"] = show.non_obvious.map({True: "💡 так", False: ""})
    st.dataframe(show.rename(columns={"p": "P(успіху)", "similarity": "текст. схожість", "gnn_score": "GNN",
                                      "non_obvious": "неочевидний", "status": "статус"}), hide_index=True, width="stretch",
                 column_config={"P(успіху)": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
    st.caption("💡 «Неочевидний» = GNN ставить компанію у топ-10, а за текстом вона поза топ-25: зв'язок знайдено через граф.")

with t2:
    m = st.columns(4)
    m[0].metric("Очікуваний дохід", f"${summ['expected_total_usd']:,.0f}")
    m[1].metric("Потрібно", f"${summ['budget_needed']:,.0f}", f"покриття ×{summ['coverage']}")
    m[2].metric("P(зібрати бюджет)", f"{summ['p_reach_budget']:.0%}")
    m[3].metric("Звернень", summ["n_outreach"])
    st.dataframe(plan, hide_index=True, width="stretch")
    with st.expander("Що входить у пакети"):
        for k, v in PACKAGES.items():
            st.markdown(f"**{k.capitalize()} — ${v['price']}**: " + "; ".join(v["perks"]))

with t3:
    if st.session_state.get("ext_err"):
        st.error(f"Пошук не вдався: {st.session_state['ext_err']}")
    elif not ext:
        st.info("Увімкни «Шукати додаткових партнерів» у боковій панелі й повтори підбір. "
                "Усе знайдене автоматично потрапляє в розділ «🗂 База партнерів».")
    else:
        st.success(f"Знайдено {len(ext)} компаній — їх додано/оновлено в базі партнерів.")
        st.warning("Це автоматично знайдені ліди: перевір контакти й факти вручну перед зверненням. "
                   "Зберігаються лише корпоративні адреси (info@, partners@…), не особисті.")
        probs = R.set_index("company_id").p
        df = pd.DataFrame([dict(компанія=x["name"], індустрія=x["industry"], **{"P(успіху)*": round(float(probs.get(x["id"], 0)), 3)},
                                сайт=x["website"], email=x["contact_email"], сторінка_контактів=x["contact_page"],
                                чому_підходить=x["evidence"], джерело=x["evidence_url"]) for x in ext])
        st.dataframe(df.sort_values("P(успіху)*", ascending=False), hide_index=True, width="stretch",
                     column_config={"сайт": st.column_config.LinkColumn(), "сторінка_контактів": st.column_config.LinkColumn(),
                                    "джерело": st.column_config.LinkColumn()})
        st.caption("* розмір і наймання студентів — оцінка за даними пошуку; граф для них не використовується.")

with t4:
    if plan.empty:
        st.info("План порожній.")
    else:
        pick = st.selectbox("Компанія з плану", plan.company_id, format_func=lambda i: f"{plan.set_index('company_id').name[i]} · "
                            f"{plan.set_index('company_id').package[i]}")
        row = plan.set_index("company_id").loc[pick]
        company = ext_by_id.get(pick) or {**S.cidx[pick]}
        if st.button("✍️ Згенерувати лист"):
            with st.spinner("Пишу лист…"):
                st.session_state["letters"][pick] = generate_letter(event, company, row.package, client=get_client())
        L = st.session_state["letters"].get(pick)
        if L:
            st.text_input("Тема", L["subject"], key=f"s_{pick}")
            st.text_area("Лист", L["body"], height=320, key=f"b_{pick}")
            st.caption(f"Джерело: {L['source']}")
        if company.get("contact_email") or company.get("contact_page"):
            st.write("Контакт:", company.get("contact_email") or company.get("contact_page"))

with t5:
    st.write("Порівняння підходів на івентах, яких моделі не бачили (3 спліти). Триває ~хвилину.")
    if st.button("Порахувати метрики"):
        with st.spinner("Рахую…"):
            st.session_state["metrics"] = S.evaluate()
    if "metrics" in st.session_state:
        st.dataframe(st.session_state["metrics"])
        st.caption("Дані синтетичні: це перевірка роботи пайплайну, а не реальної якості.")
