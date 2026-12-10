"""Emotion dimensional: arousal, dominance, valence (audEERING, wav2vec2).

Statt Kategorien („wütend“, „traurig“) schätzt das Modell
wav2vec2-large-robust-12-ft-emotion-msp-dim drei kontinuierliche Dimensionen
(dimensionales Emotionsmodell, trainiert auf dem MSP-Podcast-Korpus):
  arousal    – Erregung/Aktivierung (ruhig … aufgeregt)
  dominance  – Dominanz (unterwürfig … bestimmend)
  valence    – Valenz (negativ … positiv)
Valenz gilt in der Literatur als die am schwersten aus dem Klang zu schätzende Dimension –
sie steckt stärker im Inhalt als im Klang. Ärger (hohes arousal) ist daher eher erkennbar als Traurigkeit.

Eigene Demo statt zusammen mit Alter/Geschlecht: anderes Modell (12 statt 24 Schichten,
halb so groß) und andere Fragestellung; so lädt jede Demo nur, was sie braucht.
KEINE DIAGNOSE – nur zum Veranschaulichen bzw. höchstens zum Routing.
"""
META = {
    "title": "Emotion: arousal/dominance/valence",
    "group": 6, "order": 3,
    "summary": "Schätzt mit dem audEERING-Modell wav2vec2-large-robust-12-ft-emotion-msp-dim die drei "
               "Emotionsdimensionen arousal, dominance und valence (0..1) für die Testaufnahmen – auch dieselbe "
               "Stimme schnell vs. langsam – oder die eigene Stimme (Häkchen Mikrofon: einmal ruhig, einmal "
               "aufgeregt sprechen). Keine Diagnose.",
    "technik": ["Paralinguistik", "Emotion", "arousal", "valence", "dominance", "MSP-Podcast", "wav2vec2"],
    "links": [("Model Card emotion-msp-dim", "https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"),
              ("emotion2vec (Alternative)", "https://github.com/ddlBoJack/emotion2vec"),
              ("SpeechBrain", "https://speechbrain.github.io/")],
    "search": ["Dawn of the transformer era in speech emotion recognition Wagner 2023", "dimensional emotion model arousal valence"],
    "requires": ["torch", "transformers"],
    "mic": True,
    "download": "Modell ~660 MB (einmalig in ~/.cache/huggingface)",
}

import sys
import time

import numpy as np
import torch

import common
import _audeering
from common import say

fe, model = _audeering.load(_audeering.EMOTION, _audeering.EmotionModel)
labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

if "--mic" in sys.argv or [a for a in sys.argv[1:] if not a.startswith("-")]:
    audio, src = common.audio_from_args()
    inputs = [(src, audio)]
else:
    inputs = []
    for n in ("termin", "labor", "absagen", "stockend", "schoen"):
        inputs.append((f"{n} ({common.SAMPLES[n][1].split('-')[1]}, Tempo {common.SAMPLES[n][2]})",
                       common.read_wav(common.sample(n))))
    # gleiche Stimme, gleicher Satz, nur Tempo und Lautstärke anders → zeigt, worauf arousal reagiert
    text = "Das ist ja unglaublich, heute ist mein Geburtstag!"
    for rate, gain, label in ((0.8, 0.5, "ruhig/leise"), (1.3, 1.0, "schnell/laut")):
        a, sr = common.synth(text, "de_DE-thorsten-medium", rate)
        inputs.append((f"Geburtstag {label}", common.resample(a, sr) * gain))

say("")
say(f"{'Aufnahme':38s} " + " ".join(f"{l:>10s}" for l in labels) + "   Zeit")
for name, audio in inputs:
    t = time.time()
    with torch.no_grad():
        y = model(_audeering.inputs(fe, audio))[0].numpy()
    bars = " ".join(f"{v:5.2f} {'#' * int(np.clip(v, 0, 1) * 4):4s}" for v in y)
    say(f"{name:38s} {bars}   {time.time() - t:.2f} s")

say("\nLesehilfe: Werte ~0..1; Unterschiede zwischen Aufnahmen sind aussagekräftiger als absolute Werte.")
say("Synthetische Stimmen klingen eher neutral – mit der eigenen Stimme (ruhig vs. aufgeregt) wird der")
say("Effekt bei arousal deutlicher. KEINE DIAGNOSE; Modelllizenz CC BY-NC-SA 4.0.")
