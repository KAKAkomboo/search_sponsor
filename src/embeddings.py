"""NLP-шар: перетворює тексти на вектори.

backend="st"    — sentence-transformers (мультимовна модель, українська підтримується);
backend="tfidf" — легкий офлайн-варіант (char n-grams), для тестів без завантаження моделі;
backend="auto"  — пробує "st", інакше "tfidf".
"""
import numpy as np

ST_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


class Embedder:
    def __init__(self, backend: str = "auto"):
        self.backend, self._model, self._tfidf = backend, None, None
        if backend in ("auto", "st"):
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(ST_MODEL)
                self.backend = "st"
            except Exception as e:
                if backend == "st":
                    raise
                print(f"[embeddings] sentence-transformers недоступний ({type(e).__name__}), беру TF-IDF")
                self.backend = "tfidf"

    def fit(self, corpus):
        if self.backend == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                          lowercase=True).fit(corpus)
        return self

    def encode(self, texts) -> np.ndarray:
        texts = list(texts)
        if self.backend == "st":
            return self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        X = self._tfidf.transform(texts).toarray()
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
