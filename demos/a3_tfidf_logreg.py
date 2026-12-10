"""Intent-Klassifikation mit TF-IDF + logistischer Regression (scikit-learn).

Das kleinste „echte“ Lernverfahren für NLU: Text → Vektor aus gewichteten Wort- und
Zeichen-n-Grammen (TF-IDF) → linearer Klassifikator. Zeichen-n-Gramme (3–5 Buchstaben)
machen das Modell robust gegen Tippfehler und ASR-Fehler wie „Dermin“, weil „ermin“
trotzdem passt. Ein paar hundert Beispiele reichen für 5–10 Intents; das Modell ist
einige hundert KB groß und klassifiziert in Mikrosekunden.

Ohne Eingabe läuft ein Skriptmodus; danach kann man über stdin (Eingabezeile im Launcher)
eigene Sätze klassifizieren. Leere Zeile oder „ende“ beendet.
"""
META = {
    "title": "TF-IDF + logistische Regression",
    "group": 3, "order": 1,
    "summary": "Kleinstes lernendes NLU-Modell: TF-IDF über Wort- und Zeichen-n-Gramme, dazu "
               "LogisticRegression. Trainiert in Sekundenbruchteilen auf ~260 Template-Sätzen, "
               "zeigt Accuracy auf einem schweren Testset (Umformulierungen, Whisper-Fehler), "
               "Konfusionsmatrix, die wichtigsten Merkmale je Intent und die Modellgröße in KB. "
               "Danach eigene Sätze über die Eingabezeile klassifizieren.",
    "technik": ["TF-IDF", "character n-grams", "LogisticRegression", "intent classification",
                "Konfusionsmatrix", "Wahrscheinlichkeit/Konfidenz"],
    "links": [("scikit-learn: TfidfVectorizer",
               "https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html"),
              ("scikit-learn: LogisticRegression",
               "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html")],
    "search": ["text classification tf-idf logistic regression baseline"],
    "requires": ["sklearn"],
}

import pickle
import sys
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import FeatureUnion, make_pipeline

import common  # noqa: F401  (Pfade/Konventionen wie alle Demos)
from common import say
import _nlu_data as D

Xtr, ytr = D.xy(D.TRAIN)
Xte, yte = D.xy(D.TEST)
say(f"Training: {len(Xtr)} Sätze, {len(set(ytr))} Intents · Test: {len(Xte)} andere Sätze\n")

features = FeatureUnion([
    ("wort", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
    # char_wb = Zeichen-n-Gramme nur innerhalb von Wortgrenzen → robust gegen „Dermin“
    ("zeichen", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
])
clf = make_pipeline(features, LogisticRegression(max_iter=2000, C=10))

t = time.perf_counter()
clf.fit(Xtr, ytr)
t_train = time.perf_counter() - t
t = time.perf_counter()
pred = clf.predict(Xte)
t_pred = (time.perf_counter() - t) / len(Xte)
proba = clf.predict_proba(Xte)
size_kb = len(pickle.dumps(clf)) / 1024
acc = np.mean(np.array(pred) == np.array(yte))

say(f"Trainingszeit: {t_train * 1000:.0f} ms · Inferenz: {t_pred * 1e6:.0f} µs/Satz · "
    f"Modellgröße (pickle): {size_kb:.0f} KB · Merkmale: {len(clf[0].get_feature_names_out())}")
say(f"Accuracy Testset: {acc:.0%}   (Regex-Prototyp: "
    f"{np.mean([D.regex_intent(x) == y for x, y in D.TEST]):.0%})\n")

say("Fehler im Testset:")
for x, y, p, pr in zip(Xte, yte, pred, proba):
    if p != y:
        say(f"  „{x}“  soll {y}, erkannt {p} ({pr.max():.2f})")

labels = clf.classes_
say("\nKonfusionsmatrix (Zeile = richtig, Spalte = erkannt):")
say("            " + " ".join(f"{l[:6]:>6}" for l in labels))
for l, row in zip(labels, confusion_matrix(yte, pred, labels=labels)):
    say(f"  {l:<10}" + " ".join(f"{v:>6}" for v in row))

say("\nStärkste Merkmale je Intent (positive Gewichte der logistischen Regression):")
names = clf[0].get_feature_names_out()
coef = clf[-1].coef_
for i, l in enumerate(labels):
    top = np.argsort(coef[i])[::-1][:6]
    say(f"  {l:<10} " + ", ".join(repr(names[j].split("__", 1)[1]) for j in top))


def classify(text):
    pr = clf.predict_proba([text])[0]
    order = np.argsort(pr)[::-1]
    best = labels[order[0]]
    # Konfidenz-Schwelle: unter 0.5 lieber nachfragen als raten (Wissenskarte Ast 7)
    hint = "" if pr[order[0]] >= 0.5 else "   -> unsicher, im Dialog nachfragen"
    return f"{best} ({pr[order[0]]:.2f}), dann {labels[order[1]]} ({pr[order[1]]:.2f}){hint}"


say("\nBeispiele:")
for s in ["Ich hätte gern nen Termin", "Der Termin geht nicht, bitte löschen", "Ich wollte fragen ob die Werte da sind",
          "Blumenkohl"]:
    say(f"  „{s}“ -> {classify(s)}")

say("\nEigene Sätze über die Eingabezeile senden (leer oder „ende“ beendet):")
for line in sys.stdin:
    line = line.strip()
    if not line or line.lower() == "ende":
        break
    say(f"  -> {classify(line)}")
