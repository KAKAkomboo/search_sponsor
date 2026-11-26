# Smart Sponsor/Partner Matcher (NLP + CatBoost; далі Graph ML)

AI-система, що підбирає потенційних спонсорів під студентський івент і прогнозує
ймовірність успішного залучення.

## Статус
- [x] Синтетичні дані (`scripts/generate_data.py`)
- [x] NLP embeddings + ранжування (`src/embeddings.py`, `src/matcher.py`)
- [x] CatBoost: P(успіху) (`src/predictor.py`)
- [ ] Граф + GNN (link prediction)
- [ ] Optimization партнерських пакетів
- [ ] LLM-агент для листів
- [ ] Streamlit-демо

## Запуск
```bash
pip install -r requirements.txt
python scripts/generate_data.py
python -m scripts.run_mvp
```

## Важливо про дані
Поточні дані **синтетичні**: назви компаній вигадані, а результати спонсорства
згенеровані за заданими правилами. Метрики на них показують, що пайплайн працює,
але **не** відображають реальну якість. Для реальної оцінки потрібна історія
співпраці BEST/Студради.

## Оцінка
Спліт по івентах (тестові івенти модель не бачила). Метрики: ROC-AUC, Precision@5.
Порівнюємо CatBoost з baseline "тільки cosine similarity" та random
