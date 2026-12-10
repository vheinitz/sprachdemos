"""Alter und Geschlecht aus der Stimme schätzen (audEERING, wav2vec2).

Das Modell wav2vec2-large-robust-24-ft-age-gender (audEERING) ist ein wav2vec2-Encoder
(selbstüberwacht vortrainiert auf viel Sprache), feinjustiert auf Alter (Regression) und
Geschlecht (female / male / child). Der Altersfehler liegt im Bereich mehrerer Jahre
(genaue Werte je Testkorpus in der Model Card) – Alter ist „halbwegs zuverlässig“, nicht genau.

Warum das in die Wissenskarte gehört: Solche Schätzungen sind fürs Routing denkbar
(„Kinderstimme → einfachere Sprache“). Schlüsse auf Gesundheit sind Gesundheitsdaten
(DSGVO Art. 9) und rücken ein System in die Nähe eines Medizinprodukts.
KEINE DIAGNOSE – die Werte beschreiben eine Aufnahme, nicht einen Menschen.
"""
META = {
    "title": "Alter/Geschlecht (audEERING wav2vec2)",
    "group": 6, "order": 2,
    "summary": "Schätzt mit dem audEERING-Modell wav2vec2-large-robust-24-ft-age-gender Alter und "
               "Geschlecht (female/male/child) für die Testaufnahmen (Thorsten, Kerstin, langsam) oder die "
               "eigene Stimme. Zeigt Rechenzeit und Modellgröße. Nur zur Veranschaulichung von Paralinguistik – "
               "keine Diagnose; Lizenz des Modells nur nicht-kommerziell.",
    "technik": ["Paralinguistik", "wav2vec2", "age regression", "gender classification", "audEERING",
                "DSGVO Art. 9"],
    "links": [("Model Card age-gender", "https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender"),
              ("wav2vec 2.0 Paper", "https://arxiv.org/abs/2006.11477"),
              ("DSGVO Art. 9", "https://dsgvo-gesetz.de/art-9-dsgvo/")],
    "search": ["Speech-based age and gender prediction with transformers audEERING"],
    "requires": ["torch", "transformers"],
    "mic": True,
    "download": "Modell ~1,3 GB (einmalig in ~/.cache/huggingface)",
}

import sys
import time

import torch

import common
import _audeering
from common import say

fe, model = _audeering.load(_audeering.AGE_GENDER, _audeering.AgeGenderModel)

if "--mic" in sys.argv or [a for a in sys.argv[1:] if not a.startswith("-")]:
    audio, src = common.audio_from_args()
    inputs = [(src, audio)]
else:
    inputs = [(f"{n} ({common.SAMPLES[n][1].split('-')[1]}, Tempo {common.SAMPLES[n][2]})",
               common.read_wav(common.sample(n))) for n in ("termin", "labor", "absagen", "stockend", "schoen")]

say("")
say(f"{'Aufnahme':38s} {'Alter':>6s}  {'female':>7s} {'male':>7s} {'child':>7s}   Zeit")
for name, audio in inputs:
    t = time.time()
    with torch.no_grad():
        age, gender = model(_audeering.inputs(fe, audio))
    f, m, c = gender[0].tolist()
    say(f"{name:38s} {age.item() * 100:5.0f} J  {f:7.2f} {m:7.2f} {c:7.2f}   {time.time() - t:.2f} s")

say("\nLesehilfe: Thorsten/Kerstin sind synthetische Stimmen erwachsener Sprecher. Für Kinderstimmen")
say("gibt es die Klasse 'child' – die Schätzung ist aber grob und hängt stark von Mikrofon und Raum ab.")
say("KEINE DIAGNOSE. Alter/Geschlecht aus der Stimme sind personenbezogene Daten; Schlüsse auf")
say("Gesundheit wären Gesundheitsdaten (DSGVO Art. 9). Modelllizenz: CC BY-NC-SA 4.0.")
