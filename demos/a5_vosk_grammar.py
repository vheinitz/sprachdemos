"""Vosk: freie Erkennung vs. Erkennung gegen eine Phrasenliste (Grammatik im Erkenner).

Vosk (Alpha Cephei) basiert auf Kaldi: akustisches Modell + Aussprachelexikon + Sprachmodell
als Graph. Die kleinen Modelle (vosk-model-small-*) erlauben, zur Laufzeit eine Liste
erlaubter Phrasen zu übergeben: KaldiRecognizer(model, 16000, '["oma", "opa", "[unk]"]').
Dann sucht der Decoder nur noch Wortfolgen aus diesen Phrasen – alles andere wird "[unk]".
Das ist die moderne Kleinform der SRGS-Grammatik aus der IVR-Welt (Wissenskarte Ast 5) und
für den Sprechtrainer interessant: Bei eingeübten Antworten („Oma“, „Nudeln“) ist die
Erwartung bekannt, und die Grammatik macht die Erkennung robuster.
"""
META = {
    "title": "Vosk: frei vs. Phrasenliste",
    "group": 5, "order": 2,
    "summary": "Dieselbe Aufnahme zweimal durch Vosk: einmal mit freiem Sprachmodell, einmal mit einer Liste "
               "erlaubter Phrasen plus \"[unk]\". Zeigt Text, Wortkonfidenzen und Rechenzeit. Mit der Liste "
               "werden erwartete Antworten sicherer erkannt, Unerwartetes wird [unk] statt falschem Text.",
    "technik": ["Vosk", "Kaldi", "Grammatik", "Phrasenliste", "[unk]", "Streaming-ASR"],
    "links": [("Vosk – Projektseite", "https://alphacephei.com/vosk/"),
              ("Vosk-Modelle", "https://alphacephei.com/vosk/models"),
              ("vosk-api (GitHub)", "https://github.com/alphacep/vosk-api")],
    "search": ["vosk KaldiRecognizer grammar phrase list"],
    "requires": ["vosk"],
    "mic": True,
    "download": "nutzt ~/.cache/vosk/vosk-model-small-de-0.15 (sonst automatischer Download ~45 MB)",
}

import json
import sys
import time
from pathlib import Path

import numpy as np

import common
from common import say
from vosk import KaldiRecognizer, Model, SetLogLevel

SetLogLevel(-1)
MODEL_DIR = Path.home() / ".cache/vosk/vosk-model-small-de-0.15"
model = Model(str(MODEL_DIR)) if MODEL_DIR.exists() else Model(lang="de")

# Im Dialog hängt die aktive Grammatik vom Zustand ab: jede Frage erwartet andere Antworten.
# Kleinschreibung, nur Wörter aus dem Lexikon des Modells (sonst ignoriert Vosk sie mit Warnung).
GRAMMARS = {
    "Praxis: Anliegen?": ["ich möchte einen termin", "einen termin", "termin absagen", "meinen termin",
                          "ich kann", "leider nicht wahrnehmen", "am montag", "am freitag", "vielleicht",
                          "am fünfzehnten dezember", "um zehn uhr"],
    "Trainer: Wer hat dich abgeholt?": ["oma", "opa", "mama", "papa"],
    "Trainer: Was hast du gegessen?": ["nudeln", "pizza", "reis", "suppe", "lecker", "ähm"],
}
# (Testaufnahme, aktive Grammatik) – die letzte Zeile zeigt absichtlich eine unpassende Grammatik
CASES = [("termin", "Praxis: Anliegen?"), ("absagen", "Praxis: Anliegen?"), ("stockend", "Praxis: Anliegen?"),
         ("kind", "Trainer: Wer hat dich abgeholt?"), ("kind2", "Trainer: Was hast du gegessen?"),
         ("schoen", "Trainer: Wer hat dich abgeholt?")]


def recognize(audio: np.ndarray, grammar: list[str] | None):
    rec = KaldiRecognizer(model, common.SR, json.dumps(grammar + ["[unk]"], ensure_ascii=False)) if grammar else \
        KaldiRecognizer(model, common.SR)
    rec.SetWords(True)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
    t = time.time()
    for k in range(0, len(pcm), 8000):          # in Blöcken wie beim Streaming einspeisen
        rec.AcceptWaveform(pcm[k:k + 8000])
    res = json.loads(rec.FinalResult())
    return res.get("text", ""), res.get("result", []), time.time() - t


if "--mic" in sys.argv or [a for a in sys.argv[1:] if not a.startswith("-")]:
    a, src = common.audio_from_args()
    inputs = [(a, src, g) for g in GRAMMARS]            # eigene Aufnahme gegen alle Grammatiken
else:
    inputs = [(common.read_wav(common.sample(n)), f"„{common.sample_text(n)}“", g) for n, g in CASES]

say(f"Modell: {MODEL_DIR.name}\n")
for audio, src, gname in inputs:
    say(f"Quelle: {src}   aktive Grammatik: {gname} {GRAMMARS[gname]}")
    for label, g in (("frei        ", None), ("Phrasenliste", GRAMMARS[gname])):
        text, words, dt = recognize(audio, g)
        conf = "  ".join(f"{w['word']}({w['conf']:.2f})" for w in words)
        say(f"  {label}: {text or '(nichts)'}   [{dt:.2f} s]")
        if conf:
            say(f"                {conf}")
    say("")
say("Lesart:\n"
    "* Passt die Äußerung zur aktiven Grammatik (Praxis-Sätze, besonders der stockende), wird sie mit\n"
    "  Phrasenliste deutlich besser und schneller erkannt als frei.\n"
    "* Passt sie nicht (letzte Zeile), wird nicht zuverlässig [unk] ausgegeben, sondern oft Wörter aus der\n"
    "  Liste erzwungen – der klassische out-of-grammar false accept der IVR. Gegenmittel: Konfidenz prüfen.\n"
    "* Sehr kurze Einzelwörter (synthetisches „Oma.“) sind für beide schwer – mit eigener Stimme per --mic testen.")
