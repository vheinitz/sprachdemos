"""Einheitliche Hülle um die NLU-Verfahren aus Ast 3 – für Vergleich und Hybrid-Demo.

Jede Klasse: fit(X, y), predict(text) -> (intent, konfidenz), size_bytes(), name.
Die Einzeldemos (a3_*.py) zeigen die Verfahren ausführlich; hier nur das Nötigste,
damit k_nlu_vergleich und k_hybrid dieselben Modelle benutzen.
"""
from __future__ import annotations

import importlib.util
import os
import pickle
import tempfile

import numpy as np

import _nlu_data as D


def available(mod):
    return importlib.util.find_spec(mod) is not None


class RegexNLU:
    name = "Regex (Prototyp termin)"

    def fit(self, X, y):
        return self

    def predict(self, text):
        r = D.regex_intent(text)
        return (r or "nomatch"), (1.0 if r else 0.0)

    def size_bytes(self):
        return os.path.getsize(D._TERMIN / "nlu.py") if D.HAVE_TERMIN_NLU else 0


class TfidfNLU:
    name = "TF-IDF + LogReg"

    def fit(self, X, y):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import FeatureUnion, make_pipeline
        self.clf = make_pipeline(FeatureUnion([
            ("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))]),
            LogisticRegression(max_iter=2000, C=10))
        self.clf.fit(X, y)
        return self

    def predict(self, text):
        p = self.clf.predict_proba([text])[0]
        return self.clf.classes_[p.argmax()], float(p.max())

    def proba(self, text) -> dict:
        return dict(zip(self.clf.classes_, self.clf.predict_proba([text])[0]))

    def size_bytes(self):
        return len(pickle.dumps(self.clf))


class FastTextNLU:
    name = "fastText (quantisiert)"

    def fit(self, X, y):
        import fasttext
        d = tempfile.mkdtemp()
        self.path = os.path.join(d, "m.ftz")
        tr = os.path.join(d, "t.txt")
        with open(tr, "w") as f:
            for t, lab in zip(X, y):
                f.write(f"__label__{lab} {t.lower()}\n")
        m = fasttext.train_supervised(tr, epoch=60, lr=0.5, wordNgrams=2, minn=3, maxn=5, dim=50, bucket=20000,
                                      verbose=0, seed=1, thread=1)
        m.quantize(input=tr, retrain=True, cutoff=20000)
        m.save_model(self.path)
        self.m = m
        return self

    def predict(self, text):
        # model.f.predict statt model.predict: fasttext-wheel 0.9.2 + NumPy 2 (siehe a3_fasttext.py)
        p, lab = self.m.f.predict(text.lower() + "\n", 1, 0.0, "strict")[0]
        return lab.replace("__label__", ""), float(p)

    def size_bytes(self):
        return os.path.getsize(self.path)


class EmbeddingNLU:
    """Satz-Embedding (eingefroren) + logistische Regression als Kopf – SetFit ohne den
    kontrastiven Fine-Tuning-Schritt. Schnell zu trainieren, nutzt aber schon Bedeutung."""

    def __init__(self, model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.model_name = model
        self.name = "Embedding " + model.split("/")[-1].replace("paraphrase-", "") + " + LogReg"

    def fit(self, X, y):
        import _ipv4  # noqa: F401
        from sentence_transformers import SentenceTransformer
        from sklearn.linear_model import LogisticRegression
        self.st = SentenceTransformer(self.model_name, device="cpu")
        E = self.st.encode(X, normalize_embeddings=True, batch_size=64)
        self.head = LogisticRegression(max_iter=2000, C=10).fit(E, y)
        return self

    def predict(self, text):
        p = self.head.predict_proba(self.st.encode([text], normalize_embeddings=True))[0]
        return self.head.classes_[p.argmax()], float(p.max())

    def proba(self, text) -> dict:
        return dict(zip(self.head.classes_, self.head.predict_proba(self.st.encode([text], normalize_embeddings=True))[0]))

    def size_bytes(self):
        return sum(p.numel() for p in self.st.parameters()) * 4 + len(pickle.dumps(self.head))
