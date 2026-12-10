"""SetFit: Few-Shot-Fine-Tuning eines Satz-Embedders auf der CPU – 8 Beispiele je Intent.

SetFit (Hugging Face / Intel Labs) arbeitet in zwei Schritten:
  1. Kontrastives Fine-Tuning: Aus den wenigen Beispielen werden Satzpaare gebildet
     (gleicher Intent = „ähnlich“, verschiedener = „unähnlich“); der Sentence-Transformer
     wird so nachtrainiert, dass Sätze eines Intents im Vektorraum zusammenrücken.
  2. Klassifikationskopf: logistische Regression auf den neuen Embeddings.
Weil aus n Beispielen ~n² Paare werden, reichen 8 Sätze je Intent. Kein Prompt, kein
großes Modell, Training in Minuten auf der CPU.

Vergleich auf demselben schweren Testset: TF-IDF mit denselben 8 Beispielen je Intent und
TF-IDF mit allen ~260 Sätzen.
"""
META = {
    "title": "SetFit few-shot (8 Beispiele je Intent)",
    "group": 3, "order": 4,
    "summary": "Echtes SetFit-Training auf der CPU: paraphrase-multilingual-MiniLM-L12-v2 wird mit nur "
               "8 Beispielen je Intent kontrastiv nachtrainiert, darauf eine logistische Regression. "
               "Misst die Trainingszeit und vergleicht die Accuracy mit TF-IDF (gleiche 8 Beispiele "
               "bzw. alle Trainingssätze). Option --n 16 für mehr Beispiele.",
    "technik": ["SetFit", "few-shot", "contrastive learning", "sentence-transformers", "fine-tuning auf CPU"],
    "links": [("SetFit (GitHub)", "https://github.com/huggingface/setfit"),
              ("Paper: Efficient Few-Shot Learning Without Prompts", "https://arxiv.org/abs/2209.11055")],
    "requires": ["setfit", "sentence_transformers", "torch", "sklearn"],
    "download": "paraphrase-multilingual-MiniLM-L12-v2 ~470 MB (gemeinsam mit der MiniLM-Demo)",
}

import os
import random
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")

import numpy as np

import common  # noqa: F401
import _ipv4  # noqa: F401  (IPv6 hier nicht geroutet, siehe _ipv4.py)
from common import say
import _nlu_data as D

N = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 8
BASE = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

rnd = random.Random(0)
few = []
for intent in D.INTENTS:
    pool = [x for x in D.TRAIN if x[1] == intent]
    few += rnd.sample(pool, min(N, len(pool)))
Xf, yf = D.xy(few)
Xte, yte = D.xy(D.TEST)
label_ids = {l: i for i, l in enumerate(D.INTENTS)}
say(f"Few-Shot-Training: {len(few)} Sätze ({N} je Intent) · Test: {len(Xte)} Sätze\n")

# --- Vergleich: TF-IDF auf denselben wenigen Beispielen bzw. auf allen Daten
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline


def tfidf_acc(X, y):
    clf = make_pipeline(FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2))),
                                      ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)))]),
                        LogisticRegression(max_iter=2000, C=10))
    clf.fit(X, y)
    return np.mean(clf.predict(Xte) == np.array(yte))


acc_tf_few = tfidf_acc(Xf, yf)
acc_tf_all = tfidf_acc(*D.xy(D.TRAIN))

# --- SetFit
from datasets import Dataset
from setfit import SetFitModel, Trainer, TrainingArguments

say(f"Lade {BASE} …")
model = SetFitModel.from_pretrained(BASE, labels=D.INTENTS)
# Ausgangslage: Zentroid-Klassifikation mit dem untrainierten Embedder (wie Demo MiniLM)
E = model.model_body.encode(Xf + Xte, normalize_embeddings=True)
Ef, Et = E[:len(Xf)], E[len(Xf):]
C = np.stack([Ef[np.array(yf) == l].mean(0) for l in D.INTENTS])
acc_zero = np.mean(np.array(D.INTENTS)[(Et @ C.T).argmax(1)] == np.array(yte))

train_ds = Dataset.from_dict({"text": Xf, "label": [label_ids[y] for y in yf]})
# num_iterations = wie viele Paare je Beispiel gezogen werden (Standard 20); 1 Epoche reicht
args = TrainingArguments(batch_size=16, num_epochs=1, num_iterations=20, seed=0, report_to="none")
trainer = Trainer(model=model, args=args, train_dataset=train_ds)
say("Kontrastives Training + Klassifikationskopf (CPU) …")
t = time.perf_counter()
trainer.train()
t_train = time.perf_counter() - t

t = time.perf_counter()
pred = model.predict(Xte)
t_pred = (time.perf_counter() - t) / len(Xte)
pred = [D.INTENTS[p] if not isinstance(p, str) else p for p in (pred.tolist() if hasattr(pred, "tolist") else pred)]
acc_sf = np.mean(np.array(pred) == np.array(yte))

say(f"\nSetFit-Trainingszeit: {t_train:.0f} s · Inferenz {t_pred * 1000:.0f} ms/Satz\n")
say("Accuracy auf dem schweren Testset:")
say(f"  TF-IDF, {N} Beispiele je Intent              {acc_tf_few:>5.0%}")
say(f"  MiniLM-Zentroid ohne Training, {N} je Intent  {acc_zero:>5.0%}")
say(f"  SetFit, {N} Beispiele je Intent              {acc_sf:>5.0%}")
say(f"  TF-IDF, alle {len(D.TRAIN)} Trainingssätze          {acc_tf_all:>5.0%}")
say("\nFehler SetFit:")
for x, y, p in zip(Xte, yte, pred):
    if p != y:
        say(f"  „{x}“  soll {y}, erkannt {p}")
say(f"\nLesart: Mit denselben {N} Beispielen je Intent liegt SetFit {100 * (acc_sf - acc_tf_few):+.0f} Prozentpunkte "
    f"neben TF-IDF und {100 * (acc_sf - acc_tf_all):+.0f} neben TF-IDF mit allen {len(D.TRAIN)} Sätzen. Wertvoll, wenn "
    "es (wie beim Sprechtrainer) kaum echte Daten gibt. Preis: ~470 MB Modell, Millisekunden statt "
    "Mikrosekunden pro Satz, gut eine Minute Training. Bei 35 Testsätzen ist ein Satz ~3 Prozentpunkte.")
