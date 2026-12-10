"""Satz-Embeddings mit MiniLM (sentence-transformers): Bedeutung statt Wortgleichheit.

Ein kleiner Transformer (MiniLM, aus BERT destilliert) bildet jeden Satz auf einen Vektor
(384 Dimensionen) ab; ähnliche Bedeutung → kleiner Winkel (Kosinus-Ähnlichkeit). Damit
lassen sich Intents ohne eigenes Training erkennen: Zentroid je Intent aus den
Trainingssätzen bilden, neuer Satz → nächster Zentroid. Umformulierungen ohne gemeinsame
Wörter („Sind meine Werte zurück?“ ↔ „Liegen die Laborergebnisse vor?“) bekommen so
überhaupt eine Ähnlichkeit > 0, was TF-IDF grundsätzlich nicht kann. Die Demo zeigt aber
auch ehrlich: Ohne Nachtraining sind die Abstände klein und die Accuracy liegt unter TF-IDF.

Parameterzahlen ehrlich eingeordnet:
  all-MiniLM-L6-v2                     ~22 Mio  – nur Englisch trainiert
  paraphrase-multilingual-MiniLM-L12-v2 ~118 Mio – davon ~96 Mio Embedding-Tabelle für das
                                                   mehrsprachige Vokabular (250 000 Tokens);
                                                   der eigentliche Transformer ist ~21 Mio groß.
Die „15–30 Mio Parameter“ aus der Wissenskarte gelten also für den Transformer-Teil; ein
deutschtaugliches Modell bringt die große Vokabeltabelle mit.
"""
META = {
    "title": "Satz-Embeddings: MiniLM",
    "group": 3, "order": 3,
    "summary": "Kleine Transformer-Modelle als Satz-Embedder: zählt die Parameter (getrennt nach "
               "Vokabeltabelle und Transformer), schätzt die Größe quantisiert, klassifiziert das "
               "Testset per Zentroid und Nearest Neighbour (ohne Training) und zeigt Kosinus-Ähnlichkeiten "
               "von Umformulierungen – ehrliches Ergebnis: ohne Nachtraining schwächer als TF-IDF. Vergleich englisches all-MiniLM-L6-v2 (22 Mio) vs. "
               "mehrsprachiges paraphrase-multilingual-MiniLM-L12-v2 (118 Mio).",
    "technik": ["sentence embeddings", "MiniLM", "knowledge distillation", "cosine similarity",
                "nearest centroid", "kNN", "int8-Quantisierung"],
    "links": [("sentence-transformers", "https://www.sbert.net/"),
              ("all-MiniLM-L6-v2", "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"),
              ("paraphrase-multilingual-MiniLM-L12-v2",
               "https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
              ("Paper: MiniLM", "https://arxiv.org/abs/2002.10957")],
    "search": ["TinyBERT distillation", "Sentence-BERT Reimers Gurevych 2019"],
    "requires": ["sentence_transformers", "torch"],
    "download": "paraphrase-multilingual-MiniLM-L12-v2 ~470 MB (all-MiniLM-L6-v2 meist im Cache)",
}

import time

import numpy as np

import common  # noqa: F401
import _ipv4  # noqa: F401  (IPv6 hier nicht geroutet, siehe _ipv4.py)
from common import say
import _nlu_data as D

from sentence_transformers import SentenceTransformer

MODELS = ["sentence-transformers/all-MiniLM-L6-v2",
          "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"]

Xtr, ytr = D.xy(D.TRAIN)
Xte, yte = D.xy(D.TEST)
labels = sorted(set(ytr))

for name in MODELS:
    say(f"=== {name}")
    t = time.perf_counter()
    model = SentenceTransformer(name, device="cpu")
    say(f"geladen in {time.perf_counter() - t:.1f} s")
    tf = model[0].auto_model
    total = sum(p.numel() for p in tf.parameters())
    emb = tf.get_input_embeddings().weight.numel()
    say(f"Parameter: {total / 1e6:.0f} Mio  (Vokabeltabelle {emb / 1e6:.0f} Mio, Transformer {(total - emb) / 1e6:.0f} Mio)"
        f" · Vokabular {tf.config.vocab_size} · Schichten {tf.config.num_hidden_layers}")
    say(f"Größe: float32 ~{total * 4 / 1e6:.0f} MB, int8-quantisiert ~{total / 1e6:.0f} MB (1 Byte/Parameter)")

    t = time.perf_counter()
    Etr = model.encode(Xtr, normalize_embeddings=True, batch_size=64)
    t_tr = time.perf_counter() - t
    t = time.perf_counter()
    Ete = model.encode(Xte, normalize_embeddings=True, batch_size=1)
    t_te = (time.perf_counter() - t) / len(Xte)
    say(f"Kodieren: Training {len(Xtr)} Sätze in {t_tr:.1f} s · Test {t_te * 1000:.0f} ms/Satz")

    # Zentroid je Intent: Mittelwert der Trainingsvektoren, wieder auf Länge 1 normiert
    ytr_a = np.array(ytr)
    C = np.stack([Etr[ytr_a == l].mean(0) for l in labels])
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    pred_c = [labels[i] for i in (Ete @ C.T).argmax(1)]
    # 1-NN: nächster einzelner Trainingssatz
    pred_n = list(ytr_a[(Ete @ Etr.T).argmax(1)])
    acc_c = np.mean(np.array(pred_c) == np.array(yte))
    acc_n = np.mean(np.array(pred_n) == np.array(yte))
    say(f"Accuracy Testset: Zentroid {acc_c:.0%} · Nearest Neighbour {acc_n:.0%}  (ohne jedes Training)")
    say("Fehler (Zentroid): " + "; ".join(f"„{x}“→{p}" for x, y, p in zip(Xte, yte, pred_c) if p != y))

    say("Umformulierungen ohne gemeinsame Schlüsselwörter (Kosinus-Ähnlichkeit):")
    pairs = [("Sind meine Werte schon zurück?", "Liegen die Laborergebnisse vor?"),
             ("Ich schaffe es morgen nicht", "Ich möchte meinen Termin absagen"),
             ("Ich schaffe es morgen nicht", "Ich möchte einen Termin vereinbaren"),
             ("Blumenkohl", "Ich möchte einen Termin vereinbaren")]
    for a, b in pairs:
        ea, eb = model.encode([a, b], normalize_embeddings=True)
        say(f"  {float(ea @ eb):.2f}  „{a}“ ↔ „{b}“")
    say("")

say("Fazit: Ohne Training liegen beide Embedder unter TF-IDF + LogReg (Demo davor, ~90 %). Die "
    "Kosinus-Abstände zwischen Intents sind klein – „nicht schaffen“ ist dem Absagen nur wenig näher als "
    "dem Vereinbaren. Das englische Modell zerlegt deutsche Wörter in Stücke; das mehrsprachige ist "
    "deutschtauglicher, aber wegen der Vokabeltabelle ~5× größer. Ihre Stärke spielen Embeddings erst "
    "nach kurzem Nachtraining aus: SetFit (nächste Demo).")
