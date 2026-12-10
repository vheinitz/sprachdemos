"""Antwortlatenz messen: Frage per Piper, dann Zeit bis zum ersten Sprachbeginn.

Antwortlatenz (response latency) = Ende der Frage (TTS fertig) → erster von der VAD
erkannter Sprachbeginn. Das ist die wichtigste Fortschrittszahl für den Sprechtrainer: Wird
sie über Wochen kürzer, antwortet das Kind schneller. Dazu werden Sprechdauer, reine
Sprechzeit, Pausen innerhalb der Antwort und die Wortzahl protokolliert.

Die App wartet dabei ohne Zeitlimit (kein „keine Antwort“ nach 6 s wie im alten
dialog/main.py); erst eine Stille von 1,5 s NACH dem Sprechen beendet die Antwort.
Ohne Mikrofon wird eine synthetische Antwort mit vorgeschalteter Denkpause eingespeist.
Protokoll: data/latenz_<Datum>.jsonl – eine Zeile pro Frage.
"""
META = {
    "title": "Antwortlatenz messen",
    "group": 9, "order": 2,
    "summary": "Piper stellt eine Frage, danach misst der Listener die Antwortlatenz (Frageende → erster "
               "Sprachbeginn) ohne Zeitlimit, beendet die Antwort erst nach 1,5 s Stille und protokolliert "
               "Latenz, Sprechdauer, Pausen und Wortzahl als JSONL in data/. Ohne Mikrofon simuliert mit "
               "einer Testantwort nach 3 und 6 s Denkpause.",
    "technik": ["Antwortlatenz", "response latency", "VAD", "Endpointing", "JSONL", "Fortschrittsmetrik"],
    "links": [("Silero VAD", "https://github.com/snakers4/silero-vad")],
    "search": ["response latency children speech therapy", "time delay prompting"],
    "requires": ["faster_whisper", "sounddevice"],
    "mic": True,
}

import datetime as dt
import json
import sys
import time

import common
import _listener
from common import say

# (Frage, simulierte Antwort ohne Mikrofon, simulierte Denkpause in s)
QUESTIONS = [("Was hast du heute gegessen?", "Nudeln... lecker.", 3.0),
             ("Wen hast du heute gesehen?", "Ich habe... Lena gesehen.", 6.0)]
PAUSE_S = 1.5
use_mic = "--mic" in sys.argv
log_path = common.DATA / f"latenz_{dt.date.today().isoformat()}.jsonl"

listener = _listener.Listener(pause_s=PAUSE_S,
                              on_onset=lambda l: say(f"   ... Sprachbeginn nach {l:.2f} s"))

for i, (q, sim, think) in enumerate(QUESTIONS):
    say(f"\nFrage {i + 1}: {q}")
    if use_mic:
        common.speak(q)
        time.sleep(0.25)                       # Nachhall des Lautsprechers nicht als Antwort werten
        say("   (warte ohne Zeitlimit – antworte, wann du willst)")
        u = listener.listen()
    else:
        say(f"   (simuliert: Antwort „{sim}“ nach {think:.0f} s Denkpause, beschleunigt eingespeist)")
        u = listener.listen(_listener.with_silence(_listener.sim_answer(sim), think), speed=0)
    text, segs, _ = common.transcribe(u.audio, initial_prompt="Kind antwortet kurz.")
    rec = {"zeit": dt.datetime.now().isoformat(timespec="seconds"), "frage": q,
           "latenz_s": round(u.latency_s, 2), "dauer_s": round(u.duration_s, 2),
           "sprechzeit_s": round(u.speech_s, 2), "pausen_s": [round(p, 2) for p in u.pauses_s],
           "woerter": len(text.split()), "text": text,
           "konfidenz": round(sum(s.avg_logprob for s in segs) / len(segs), 2) if segs else None,
           "quelle": "mikrofon" if use_mic else "simuliert"}
    say(f"   Antwortlatenz {rec['latenz_s']:.2f} s · Dauer {rec['dauer_s']:.2f} s · Sprechzeit "
        f"{rec['sprechzeit_s']:.2f} s · Pausen {rec['pausen_s']} · {rec['woerter']} Wörter")
    say(f"   erkannt: {text!r}")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

say(f"\nProtokoll angehängt: {log_path}")
if not use_mic:
    say("Simuliert: Die Testaufnahme hat 0,5 s Stille vor dem ersten Wort, daher Latenz ≈ Denkpause + 0,5 s.")
    say("Die Latenz kommt nur aus der VAD und hängt nicht davon ab, ob Whisper richtig erkennt.")
    say("Für den Fortschritt zählt der Verlauf über Wochen, nicht ein einzelner Wert.")
