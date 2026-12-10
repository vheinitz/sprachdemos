"""Trainingsdaten aus Templates erzeugen – Mini-DSL im Stil von Chatette/Chatito.

Statt hunderte Sätze von Hand zu schreiben, beschreibt man Satzmuster mit Alternativen,
optionalen Teilen und Slots. Der Generator bildet das kartesische Produkt und zieht daraus
eine Stichprobe. Slots werden mit annotiert (Text + Wert), so entstehen gleichzeitig
Trainingsdaten für Intent-Klassifikation UND Slot-Filling.

Die DSL selbst steckt in _templates.py (gut 100 Zeilen); die Grammatik der Praxis-Intents
in _nlu_data.py. Ausgabe: data/nlu_templates.jsonl (eine Zeile pro Satz) – das Format,
das die anderen Demos und gängige Werkzeuge (Rasa, spaCy) leicht einlesen.
"""
META = {
    "title": "Template-Generator (Chatette-Stil)",
    "group": 4, "order": 1,
    "summary": "Aus wenigen Satzmustern hunderte gelabelte Sätze: {a|b} Alternativen, [x] optional, "
               "@date/@time Slots. Zeigt Schritt für Schritt, wie ein Template expandiert, wie viele "
               "Varianten jede Grammatikzeile ergibt, Beispiele je Intent mit Slot-Annotation, und "
               "exportiert alles als JSONL nach data/.",
    "technik": ["data generation", "template grammar", "Chatette", "Chatito", "slot annotation", "JSONL"],
    "links": [("Chatette (GitHub)", "https://github.com/SimGus/Chatette"),
              ("Chatito (GitHub)", "https://github.com/rodrigopivi/Chatito")],
    "search": ["synthetic training data NLU intent templates"],
    "requires": [],
}

import json
import random

import common
from common import say
import _templates as T
import _nlu_data as D

demo = "ich {möchte|würde gern} {einen|nen} Termin [@date] {vereinbaren|machen}"
say("Ein Template:")
say(f"  {demo}")
say("  {a|b} = genau eine Alternative · [x] = optional · @date = Slot mit Werten aus SLOTS\n")
say("Vorsicht: Der Generator kennt keine Grammatik – „Termin auf am 15.12.“ entsteht, wenn ein Slot-Wert "
    "nicht zur Präposition passt. Templates deshalb stichprobenartig lesen.\n")
out = T.expand(demo)
say(f"ergibt {len(out)} verschiedene Sätze (2 × 2 × (1+8) × 2), z. B.:")
for text, slots in random.Random(3).sample(out, 6):
    say(f"  {text:<60} {slots}")

say(f"\nSlot-Werte: " + "; ".join(f"@{k}: {len(v)} Werte" for k, v in T.SLOTS.items()))
say("\nGrammatik der Praxis-Intents (Varianten je Template-Zeile):")
total = 0
for intent, templates in D.GRAMMAR.items():
    counts = [len(T.expand(t)) for t in templates]
    total += sum(counts)
    say(f"  {intent:<11} {len(templates)} Zeilen -> {sum(counts):>5} Sätze  ({', '.join(map(str, counts))})")
say(f"  zusammen {total} mögliche Sätze; die Demos ziehen davon 40 je Intent (Stichprobe, seed fest)\n")

data = T.generate(D.GRAMMAR, per_intent=40, seed=7)
for intent in D.GRAMMAR:
    ex = [d for d in data if d["intent"] == intent][:3]
    say(f"[{intent}]")
    for d in ex:
        say(f"   {d['text']}" + (f"   {d['slots']}" if d["slots"] else ""))

path = common.DATA / "nlu_templates.jsonl"
with open(path, "w", encoding="utf-8") as f:
    for d in data:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
say(f"\n{len(data)} Sätze gespeichert: {path}")
say("Grenze: Template-Daten sind sauber und gleichförmig. Echte Sprache hat Füllwörter, Abbrüche und "
    "ASR-Fehler → Augmentierung und TTS→ASR-Schleife (nächste Demos).")
