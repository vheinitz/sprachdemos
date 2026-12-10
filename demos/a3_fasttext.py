"""Intent-Klassifikation mit fastText (supervised) – inklusive Quantisierung.

fastText (Facebook AI Research) lernt Wortvektoren und Subwort-Vektoren (Zeichen-n-Gramme)
zusammen mit einem linearen Klassifikator. Training auf der CPU in Sekunden, Modell nach
quantize() oft unter 1 MB. Für 5–10 Intents mit ein paar hundert Beispielen ist das
praktisch so gut wie TF-IDF + LogReg, aber mit eigener, sehr schneller C++-Inferenz –
gedacht für Geräte mit wenig Speicher.
"""
META = {
    "title": "fastText (supervised, quantisiert)",
    "group": 3, "order": 2,
    "summary": "fastText trainiert auf denselben Template-Sätzen einen Intent-Klassifikator mit "
               "Subwort-Informationen (minn/maxn = Zeichen-n-Gramme). Gezeigt werden Trainingszeit, "
               "Accuracy auf dem schweren Testset und die Modellgröße vor und nach quantize() – "
               "von einigen MB auf wenige hundert KB.",
    "technik": ["fastText", "subword n-grams", "supervised", "quantize", "product quantization"],
    "links": [("fastText", "https://fasttext.cc/"),
              ("fastText: Text classification tutorial", "https://fasttext.cc/docs/en/supervised-tutorial.html"),
              ("Paper: Bag of Tricks for Efficient Text Classification", "https://arxiv.org/abs/1607.01759")],
    "requires": ["fasttext"],
}

import os
import shutil
import tempfile
import time

import fasttext

import common
from common import say
import _nlu_data as D


def predict(model, text, k=2):
    """Umgeht einen Fehler von fasttext-wheel 0.9.2 mit NumPy 2: model.predict() ruft intern
    np.array(..., copy=False) auf und wirft deshalb ValueError. Die C++-Methode model.f.predict
    liefert dieselben (Wahrscheinlichkeit, Label)-Paare ohne diesen Umweg."""
    res = model.f.predict(text.lower().replace("\n", " ") + "\n", k, 0.0, "strict")
    return [(lab.replace("__label__", ""), p) for p, lab in res]


tmp = tempfile.mkdtemp()
train_txt = os.path.join(tmp, "train.txt")
with open(train_txt, "w") as f:
    for text, intent in D.TRAIN:
        f.write(f"__label__{intent} {text.lower()}\n")

say(f"Training: {len(D.TRAIN)} Sätze · Test: {len(D.TEST)} andere Sätze\n")
t = time.perf_counter()
# wordNgrams=2: Wortpaare; minn/maxn: Zeichen-n-Gramme 3..5 → „dermin“ teilt „ermin“ mit „termin“.
# bucket = Größe der Hash-Tabelle für n-Gramme. Standard 2 Mio × dim 50 × 4 Byte = 400 MB –
# für ein paar hundert Sätze absurd; 20 000 Buckets reichen und ergeben wenige MB.
model = fasttext.train_supervised(train_txt, epoch=60, lr=0.5, wordNgrams=2, minn=3, maxn=5, dim=50,
                                  bucket=20000, loss="softmax", verbose=0, seed=1, thread=1)
t_train = time.perf_counter() - t

full = os.path.join(tmp, "intent.bin")
model.save_model(full)


def evaluate(m):
    t = time.perf_counter()
    preds = [predict(m, x, 1)[0][0] for x, _ in D.TEST]
    dt = (time.perf_counter() - t) / len(D.TEST)
    acc = sum(p == y for p, (_, y) in zip(preds, D.TEST)) / len(D.TEST)
    return acc, dt, preds


acc, dt, preds = evaluate(model)
say(f"Trainingszeit {t_train:.2f} s · Inferenz {dt * 1e6:.0f} µs/Satz · Accuracy {acc:.0%} · "
    f"Größe {os.path.getsize(full) / 1e6:.1f} MB")

# quantize: Produktquantisierung der Vektoren + Abschneiden seltener Merkmale.
# cutoff = nur die N wichtigsten Wörter/n-Gramme behalten; retrain = danach nachtrainieren.
t = time.perf_counter()
model.quantize(input=train_txt, qnorm=True, retrain=True, cutoff=20000)
qpath = os.path.join(tmp, "intent.ftz")
model.save_model(qpath)
qacc, qdt, qpreds = evaluate(model)
say(f"quantisiert ({time.perf_counter() - t:.1f} s): Accuracy {qacc:.0%} · Größe {os.path.getsize(qpath) / 1e3:.0f} KB\n")

say("Fehler (quantisiertes Modell):")
for (x, y), p in zip(D.TEST, qpreds):
    if p != y:
        say(f"  „{x}“  soll {y}, erkannt {p}")

say("\nBeispiele mit den zwei wahrscheinlichsten Intents:")
for s in ["Ich hätte gern nen Termin", "Der Termin geht nicht, bitte löschen", "Blumenkohl"]:
    say(f"  „{s}“ -> " + ", ".join(f"{l} ({p:.2f})" for l, p in predict(model, s)))
say("\nHinweis: Mit Standard-bucket (2 Mio) wäre das unquantisierte Modell 400 MB groß – fast alles "
    "leere Hash-Tabelle. quantize() komprimiert die Vektoren (product quantization) und schneidet die "
    "Tabelle auf das Benötigte zu.")
shutil.rmtree(tmp, ignore_errors=True)
