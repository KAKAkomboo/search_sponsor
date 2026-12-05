"""Streamlit-демо.  Запуск:  streamlit run app.py"""
import os

import pandas as pd
import streamlit as st

from src.agent import generate_letter
from src.llm import get_client
from src.optimizer import PACKAGES, optimize_packages
from src.pipeline import SponsorSystem
from src.prospector import ClaudeWebProspector, DdgsProspector, to_company_records

st.set_page_config(page_title="Sponsor Matcher", page_icon="🤝", layout="wide")
st.title("🤝 Smart Sponsor/Partner Matcher")
st.caption("NLP embeddings · GraphSAGE · XGBoost · MILP-оптимізація пакетів · LLM-листи · пошук нових партнерів")


@st.cache_resource(show_spinner="Навчаю моделі (embeddings → граф → GNN → XGBoost)…")
def load_system(data_dir, backend):
    return SponsorSystem(data_dir, backend).fit()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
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

S = load_system(data_dir, backend)
st.sidebar.caption(f"Embeddings: {S.matcher.emb.backend} · компаній: {len(S.companies)} · івентів: {len(S.events)}")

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
                leads = prosp.find(event, n=n_web, known_names=[c["name"] for c in S.companies],
                                   allowed_industries=S.builder.industries)
                ext = to_company_records(leads, S.matcher, S.companies)
        except Exception as e:
            ext_err = f"{type(e).__name__}: {e}"
    R = S.recommend(event, external=ext)
    top = R.head(40)
    plan, summ = optimize_packages(top, top.p.values, budget, max_outreach, gold_slots, silver_slots, max_per_ind)
    st.session_state.update(event=event, R=R, plan=plan, summ=summ, ext=ext, ext_err=ext_err, letters={})

if "R" not in st.session_state:
    st.info("Заповни дані про івент і натисни «Підібрати спонсорів».")
    st.stop()

event, R, plan, summ, ext = (st.session_state[k] for k in ("event", "R", "plan", "summ", "ext"))
ext_by_id = {x["id"]: x for x in ext}
t1, t2, t3, t4, t5 = st.tabs(["📊 Рейтинг", "📦 План пакетів", "🌐 Нові партнери з інтернету", "✉️ Листи", "🧪 Якість моделей"])

with t1:
    st.write(f"Теми івента: **{', '.join(event['topics'])}**")
    show = R.head(25).copy()
    show["non_obvious"] = show.non_obvious.map({True: "💡 так", False: ""})
    st.dataframe(show.rename(columns={"p": "P(успіху)", "similarity": "текст. схожість", "gnn_score": "GNN",
                                      "non_obvious": "неочевидний"}), hide_index=True, width="stretch",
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
        st.info("Увімкни «Шукати додаткових партнерів» у боковій панелі й повтори підбір.")
    else:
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
