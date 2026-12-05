# Smart Sponsor/Partner Matcher

AI-система для відділу FR: знаходить потенційних спонсорів під конкретний студентський івент,
прогнозує ймовірність згоди, підбирає оптимальні партнерські пакети, пише персоналізовані листи
і **шукає додаткових партнерів в інтернеті** з публічними корпоративними контактами.

## Архітектура
| Етап | Файл | Технологія |
|---|---|---|
| Дані | `scripts/generate_data.py` | синтетичний генератор (компанії, івенти, історія) |
| NLP | `src/embeddings.py`, `src/matcher.py` | sentence-transformers (multilingual) / TF-IDF, cosine |
| Граф + GNN | `src/graph.py`, `src/gnn.py` | GraphSAGE, link prediction company–event (NumPy) |
| Прогноз | `src/predictor.py` | XGBoost (+ GNN-скор як фіча, out-of-fold) |
| Пакети | `src/optimizer.py` | MILP (`scipy.optimize.milp`), Monte-Carlo P(зібрати бюджет) |
| Листи | `src/agent.py` | Claude API (є шаблонний фолбек) |
| Веб-пошук | `src/prospector.py` | Claude + `web_search` або DuckDuckGo |
| Склейка / UI | `src/pipeline.py`, `app.py` | Streamlit |

## Запуск
```bash
pip install -r requirements.txt
python scripts/generate_data.py
python -m scripts.run_full --backend tfidf     # метрики + демо + план пакетів
streamlit run app.py                           # інтерфейс
```
Для листів та пошуку через Claude: `export ANTHROPIC_API_KEY=...` (Windows PowerShell: `$env:ANTHROPIC_API_KEY="..."`).
Модель задається змінною `CLAUDE_MODEL` (за замовчуванням `claude-sonnet-5-5`).

## Результати (синтетичні дані, TF-IDF, 3 спліти по івентах)
| Модель | ROC-AUC | Precision@5 |
|---|---|---|
| Cosine similarity (baseline) | 0.660 | 0.487 |
| GNN (GraphSAGE) | 0.738 | 0.540 |
| XGBoost (без графа) | 0.738 | 0.593 |
| XGBoost + GNN-фіча | 0.731 | 0.600 |
| Random | 0.500 | 0.361 |

**Чесний висновок:** і GNN, і XGBoost помітно кращі за чисту текстову схожість. Додавання GNN-скору до XGBoost
**не дало статистично помітного приросту** (різниця в межах шуму на ~10 тестових івентах). Цінність GNN —
у «неочевидних» кандидатах (💡 в UI): компанії, які за текстом далекі від івента, але граф зв'язків підказує схожість.
На реальних даних результат може відрізнятися.

## Важливо
- **Дані синтетичні** (вигадані компанії; успіх згенерований за правилами) — метрики підтверджують роботу пайплайну,
  а не реальну якість. Для оцінки на реальності потрібна історія BEST/Студради.
- **Без витоків:** спліт по івентах; GNN-фіча для XGBoost рахується out-of-fold; у GNN supervision-івенти не мають
  своїх ребер у графі (cold-start). Гіперпараметри GNN (`wd`, епохи) підбирались на тих самих спліт-ах — це оптимістично.
- **GNN на NumPy**: вручну написаний backprop, перевірений чисельним градієнтом (`tests/test_gnn_grad.py`).
  Для великих графів переходь на PyTorch Geometric.
- **Веб-пошук:** лише публічні корпоративні контакти; особисті адреси відкидаються. Знайдені ліди треба перевіряти
  вручну; дотримуйся закону про захист персональних даних та правил розсилок. Зовнішні компанії скоряться без GNN
  (їх немає в графі), розмір/«наймає студентів» — оцінка.
- Реальні виклики Claude/веб-пошуку в розробці не запускались (немає ключа) — протестовано на підставних клієнтах.

## Тести
```bash
PYTHONPATH=. python tests/test_gnn_grad.py
PYTHONPATH=. python tests/test_agent_prospector.py
PYTHONPATH=. python tests/test_app.py
```
