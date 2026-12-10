"""Whisper mit initial_prompt und hotwords: Erwartungen weich vorgeben statt Grammatik.

Whisper ist ein Decoder mit Sprachmodell-Anteil: Text vor dem eigentlichen Audio
(initial_prompt) wird als „vorheriger Kontext“ behandelt und verschiebt die Wortwahl in
Richtung der dort vorkommenden Wörter und Schreibweisen. hotwords (faster-whisper) ist
eine ähnliche, kürzere Liste. Anders als eine SRGS-Grammatik oder Vosk-Phrasenliste
verbietet das nichts – es macht Erwartetes nur wahrscheinlicher. Der Prototyp nutzt
initial_prompt mit Praxis-Sätzen (archive/termin/asr.py).
Achtung: Ein zu starker Prompt kann auch halluzinieren lassen (Prompt-Wörter erscheinen,
obwohl nicht gesagt).
"""
META = {
    "title": "Whisper: initial_prompt und hotwords",
    "group": 5, "order": 3,
    "summary": "Dieselben Aufnahmen durch Whisper small: ohne Kontext, mit initial_prompt (Praxis- bzw. "
               "Sprechtrainer-Wörter) und mit hotwords. Zeigt, wie stark ein weicher Kontext die Erkennung "
               "stockender oder kurzer Äußerungen verändert – die Zwischenform zwischen Freitext und Grammatik.",
    "technik": ["Whisper", "initial_prompt", "hotwords", "Kontext-Biasing", "Halluzination"],
    "links": [("faster-whisper (Parameter von transcribe)", "https://github.com/SYSTRAN/faster-whisper"),
              ("OpenAI Cookbook: Whisper prompting guide",
               "https://cookbook.openai.com/examples/whisper_prompting_guide")],
    "search": ["whisper initial_prompt contextual biasing"],
    "requires": ["faster_whisper"],
    "mic": True,
}

import sys
import time

import common
from common import say

PROMPTS = {
    "praxis": "Telefonat mit der Arztpraxis. Ich möchte einen Termin vereinbaren. Ich möchte meinen Termin "
              "ändern. Laborergebnis. Am 15. Dezember. Nächsten Montag.",
    "trainer": "Kind antwortet kurz: Oma. Opa. Mama. Papa. Nudeln. Lecker. Lena.",
}
HOT = {"praxis": "Termin Laborergebnis Dezember", "trainer": "Oma Opa Nudeln lecker"}

if "--mic" in sys.argv or [a for a in sys.argv[1:] if not a.startswith("-")]:
    a, src = common.audio_from_args()
    cases = [(a, src, k) for k in PROMPTS]
else:
    cases = [(common.read_wav(common.sample(n)), f"„{common.sample_text(n)}“", k)
             for n, k in (("stockend", "praxis"), ("termin", "praxis"), ("kind", "trainer"), ("kind2", "trainer"),
                          ("schoen", "praxis"))]

common.whisper("small")
for audio, src, kind in cases:
    say(f"\nQuelle: {src}   Kontext: {kind}")
    for label, kw in (("ohne Kontext  ", {}), ("initial_prompt", {"initial_prompt": PROMPTS[kind]}),
                      ("hotwords      ", {"hotwords": HOT[kind]})):
        t = time.time()
        text, segs, _ = common.transcribe(audio, "small", **kw)
        lp = min((s.avg_logprob for s in segs), default=float("nan"))
        say(f"  {label}: {text or '(nichts)':60s}  avg_logprob {lp:5.2f}  [{time.time() - t:.2f} s]")
say("\nLesart:\n"
    "* Kontext hilft bei Fachwörtern und stockender Sprache („Dermin“ → „Termin“) und hebt avg_logprob,\n"
    "  verbietet aber nichts.\n"
    "* Sehr kurze Ein-Wort-Antworten (synthetisch „Oma.“, „Nudeln … lecker“) erkennt Whisper schlecht oder\n"
    "  halluziniert („Ja, ja“) – auch mit Prompt. Für den Sprechtrainer Stufe 1 spricht das für eine\n"
    "  Phrasenliste (Vosk) oder einen Abgleich gegen erwartete Wörter; mit echter Stimme per --mic prüfen.\n"
    "* Letzte Aufnahme: Praxis-Kontext auf einen Kindersatz – prüfen, ob Prompt-Wörter hineingezogen werden.")
