# Запуск з кореня: PYTHONPATH=. python tests/test_app.py
import os
os.environ.pop("ANTHROPIC_API_KEY", None)
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("../app.py", default_timeout=240).run()
assert not at.exception, at.exception
at.sidebar.text_input[0].set_value("data/synthetic")
at.sidebar.selectbox[0].set_value("tfidf").run()
[b for b in at.button if "Підібрати" in b.label][0].click().run()
assert not at.exception, [e.value for e in at.exception]
print("tabs:", [t.label for t in at.tabs])
print("metrics:", [m.label + "=" + m.value for m in at.metric])
print("dataframes:", len(at.dataframe))
[b for b in at.button if "лист" in b.label][0].click().run()
assert not at.exception, [e.value for e in at.exception]
print("letter subject:", [t.value for t in at.text_input if t.label == "Тема"])
