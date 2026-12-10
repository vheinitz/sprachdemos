"""NLU-Vergleich: Regex vs. TF-IDF vs. fastText vs. Embedding – gleiche Daten, eine Tabelle.

Alle Verfahren lernen aus denselben ~260 Template-Sätzen (_nlu_data.TRAIN) und werden auf
demselben schweren Testset gemessen (Umformulierungen, Füllwörter, Whisper-Fehler).
Spalten: Accuracy, Modellgröße, Trainingszeit, Latenz pro Satz – genau die Abwägung aus
der Wissenskarte (Ast 3): „KB–wenige MB“ gegen „versteht Umformulierungen“.

Dazu eine Fehlermatrix: Welcher Testsatz wird von welchem Verfahren verfehlt? Sätze, an
denen alle scheitern, zeigen Lücken in den Trainingsdaten, nicht im Verfahren.
Fehlende Pakete werden übersprungen. SetFit (~1 min Training) mit --setfit, die
LLM-Variante steht in a3_llm_gbnf.py (zu langsam für die Tabelle).
"""
META = {
    "title": "NLU-Vergleich: Regex · TF-IDF · fastText · Embedding",
    "group": "K", "order": 11,
    "summary": "Alle NLU-Verfahren aus Ast 3 auf denselben Daten: Accuracy auf dem schweren Testset, "
               "Modellgröße, Trainingszeit und Latenz in einer Tabelle, dazu eine Matrix, welcher "
               "Satz von welchem Verfahren verfehlt wird. Option --setfit nimmt SetFit mit auf "
               "(gut eine Minute länger).",
    "combines": ["Regex-NLU", "TF-IDF + LogReg", "fastText", "MiniLM-Embedding", "SetFit (optional)"],
    "technik": ["benchmark", "accuracy", "latency", "model size", "error analysis"],
    "links": [("scikit-learn", "https://scikit-learn.org/"), ("fastText", "https://fasttext.cc/"),
              ("sentence-transformers", "https://www.sbert.net/"),
              ("SetFit (GitHub)", "https://github.com/huggingface/setfit")],
    "requires": ["sklearn"],
}

import sys
import time

import common  # noqa: F401
from common import say
import _nlu_data as D
import _nlu_models as M

Xtr, ytr = D.xy(D.TRAIN)
candidates = [(M.RegexNLU, None), (M.TfidfNLU, "sklearn"), (M.FastTextNLU, "fasttext"),
              (lambda: M.EmbeddingNLU("sentence-transformers/all-MiniLM-L6-v2"), "sentence_transformers"),
              (M.EmbeddingNLU, "sentence_transformers")]

results = []
for make, mod in candidates:
    if mod and not M.available(mod):
        say(f"übersprungen (Paket {mod} fehlt)")
        continue
    m = make()
    say(f"trainiere {m.name} …")
    t = time.perf_counter()
    m.fit(Xtr, ytr)
    t_fit = time.perf_counter() - t
    t = time.perf_counter()
    preds = [m.predict(x)[0] for x, _ in D.TEST]
    lat = (time.perf_counter() - t) / len(D.TEST)
    acc = sum(p == y for p, (_, y) in zip(preds, D.TEST)) / len(D.TEST)
    results.append((m.name, acc, m.size_bytes(), t_fit, lat, preds))

if "--setfit" in sys.argv and M.available("setfit"):
    import os
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import _ipv4  # noqa: F401
    from datasets import Dataset
    from setfit import SetFitModel, Trainer, TrainingArguments
    say("trainiere SetFit (alle Trainingssätze, 1 Epoche) …")
    sf = SetFitModel.from_pretrained("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", labels=D.INTENTS)
    ids = {l: i for i, l in enumerate(D.INTENTS)}
    t = time.perf_counter()
    Trainer(model=sf, args=TrainingArguments(batch_size=16, num_epochs=1, num_iterations=5, report_to="none"),
            train_dataset=Dataset.from_dict({"text": Xtr, "label": [ids[y] for y in ytr]})).train()
    t_fit = time.perf_counter() - t
    t = time.perf_counter()
    preds = [D.INTENTS[p] if not isinstance(p, str) else p for p in sf.predict([x for x, _ in D.TEST]).tolist()]
    lat = (time.perf_counter() - t) / len(D.TEST)
    acc = sum(p == y for p, (_, y) in zip(preds, D.TEST)) / len(D.TEST)
    size = sum(p.numel() for p in sf.model_body.parameters()) * 4
    results.append(("SetFit multilingual-MiniLM", acc, size, t_fit, lat, preds))


def fmt_size(b):
    return f"{b / 1e3:.0f} KB" if b < 1e6 else f"{b / 1e6:.0f} MB"


say(f"\nTestset: {len(D.TEST)} Sätze, {len(D.INTENTS)} Intents\n")
say(f"   {'Verfahren':<46}{'Accuracy':>9}{'Größe':>10}{'Training':>10}{'Latenz':>11}")
for k, (name, acc, size, t_fit, lat, _) in enumerate(results, 1):
    say(f"{k}  {name:<46}{acc:>9.0%}{fmt_size(size):>10}{t_fit:>9.1f}s{lat * 1000:>9.2f}ms")

say("\nWer verfehlt welchen Satz? (x = falsch, Spalte = Nummer aus der Tabelle)")
say("  " + "".join(f" {k}" for k in range(1, len(results) + 1)))
for i, (text, gold) in enumerate(D.TEST):
    marks = "".join(" x" if r[5][i] != gold else " ." for r in results)
    if "x" in marks:
        say(f"  {marks}   [{gold}] {text}")
say("\nLesart: Regex ist winzig, scheitert aber an allem, was nicht vorgesehen ist. TF-IDF und fastText "
    "holen mit KB-großen Modellen fast alles. Eingefrorene Embeddings brauchen hunderte MB und sind ohne "
    "Fine-Tuning nicht automatisch besser – Vorsprung bringen sie erst bei wirklich neuen Formulierungen "
    "oder als SetFit. Bei 35 Testsätzen ist ein Satz ~3 Prozentpunkte.")
