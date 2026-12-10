"""Kaskade: erst schnelles Modell, nur bei Unsicherheit dasselbe Audio nochmal größer.

Statt immer das größte Modell zu nehmen (langsam) oder immer das kleinste (ungenau),
entscheidet ein Konfidenzwert: Ist die erste Erkennung sicher, wird sie genommen; sonst
wird dasselbe Audio mit einem stärkeren Verfahren erneut erkannt:
  Stufe 1: small, beam 1 (greedy)           – schnell
  Stufe 2: small, beam 5                    – etwas genauer, gleiches Modell
  Stufe 3: large-v3-turbo, beam 5           – Whisper large-v3 mit 4 statt 32 Decoder-Schichten
So zahlt man die Rechenzeit nur bei den schwierigen Äußerungen (stockend, leise, Einzelwort).
"""
META = {
    "title": "Kaskade: small → large-v3-turbo",
    "group": 7, "order": 3,
    "summary": "Erkennt jede Aufnahme zuerst schnell (small, greedy). Liegt die Wort-Konfidenz unter der "
               "Schwelle, wird dasselbe Audio mit beam 5 und danach mit large-v3-turbo erneut erkannt. "
               "Zeigt je Stufe Text, Konfidenz und Rechenzeit und am Ende, wie viel Zeit die Kaskade "
               "gegenüber „immer groß“ spart.",
    "technik": ["Kaskade", "cascade", "large-v3-turbo", "beam search", "greedy decoding", "Konfidenzschwelle"],
    "links": [("whisper-large-v3-turbo (Hugging Face)", "https://huggingface.co/openai/whisper-large-v3-turbo"),
              ("faster-whisper", "https://github.com/SYSTRAN/faster-whisper")],
    "requires": ["faster_whisper"],
    "mic": True,
    "download": "large-v3-turbo (CTranslate2) ~1,6 GB",
}

import sys
import time

import numpy as np

import common
from common import say

THRESHOLD = 0.75          # Mittel der Wortwahrscheinlichkeiten; darunter nächste Stufe
STAGES = [("small", 1), ("small", 5), ("large-v3-turbo", 5)]


def run(audio, size, beam):
    t = time.time()
    text, segs, _ = common.transcribe(audio, size=size, beam_size=beam, word_timestamps=True)
    words = [w for s in segs for w in s.words]
    conf = float(np.mean([w.probability for w in words])) if words else 0.0
    return text, conf, time.time() - t


if "--mic" in sys.argv or [a for a in sys.argv[1:] if not a.startswith("-")]:
    audio, src = common.audio_from_args()
    inputs = [(src, audio)]
else:
    inputs = [(f"„{common.sample_text(n)}“", common.read_wav(common.sample(n)))
              for n in ("termin", "stockend", "kind", "schoen")]

# Modelle vorab laden, damit die Ladezeit nicht in die Messung fällt
for size in {s for s, _ in STAGES}:
    common.whisper(size)
    run(np.zeros(common.SR, np.float32), size, 1)          # Aufwärmen

say(f"\nSchwelle: Wort-Konfidenz Ø < {THRESHOLD} → nächste Stufe\n")
t_cascade = t_big = 0.0
for src, audio in inputs:
    say(f"== {src}")
    for i, (size, beam) in enumerate(STAGES):
        text, conf, dt = run(audio, size, beam)
        t_cascade += dt
        ok = conf >= THRESHOLD
        say(f"   Stufe {i + 1}: {size:15s} beam {beam}  {dt:5.2f} s  Konfidenz {conf:.2f}  {'OK ' if ok else '-> '} {text}")
        if ok:
            break
    text, conf, dt = run(audio, *STAGES[-1])
    t_big += dt
    say(f"   (zum Vergleich immer groß: {dt:.2f} s, Konfidenz {conf:.2f}: {text})\n")

say(f"Rechenzeit Kaskade {t_cascade:.1f} s  vs. immer large-v3-turbo {t_big:.1f} s")
say("Bei klaren Sätzen genügt Stufe 1; Zeit kostet nur, was schwierig ist. Wenn auch das große")
say("Modell unsicher bleibt, ist das ein Signal für die Bestätigungsstrategie (siehe Demo Konfidenz).")
