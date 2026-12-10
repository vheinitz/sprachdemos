"""Komplette Sprachkette ASR → NLU → Dialogmanager → TTS mit Zeitmessung je Stufe.

Ein Mini-Assistent aus den Einzeldemos von Ast 1:
  ASR  faster-whisper small (CPU, int8), Satzende per Silero-VAD (nur im Mikrofonmodus)
  NLU  Regex-Intents/Slots (demos/_nlu.py)
  DM   FSM-Dialogmanager (demos/_fsm.py)
  TTS  Piper (thorsten)
Ohne Mikrofon spricht eine zweite Piper-Stimme (kerstin) die Anrufersätze; die gehen
wirklich durch Whisper – so sieht man echte ASR-Fehler und die Latenz jeder Stufe.
Mit Mikrofon: frei sprechen, die Äußerung endet nach 1 s Pause (VAD).
--still: keine Wiedergabe (nur Text und Zeiten).
"""
META = {
    "title": "Sprachkette: ASR → NLU → FSM → TTS",
    "group": "K", "order": 1,
    "summary": "Mini-Telefonassistent aus allen Bausteinen von Ast 1 mit Zeitmessung pro Stufe (ASR, NLU, "
               "Dialog, TTS) und Gesamtlatenz bis zur Antwort. Ohne Mikrofon spricht eine zweite Piper-Stimme "
               "den Anrufer, das Audio läuft echt durch Whisper. Mit Mikrofon frei sprechen; die Äußerung "
               "endet nach 1 s Pause.",
    "combines": ["ASR: faster-whisper", "VAD: Silero", "NLU: Regex", "Dialogmanager: FSM", "TTS: Piper"],
    "technik": ["Pipeline", "Latenz", "Halbduplex", "Endpointing", "Echtzeitfaktor"],
    "links": [("faster-whisper", "https://github.com/SYSTRAN/faster-whisper"),
              ("Silero VAD", "https://github.com/snakers4/silero-vad"),
              ("Piper", "https://github.com/rhasspy/piper")],
    "search": ["spoken dialogue system pipeline latency"],
    "requires": ["faster_whisper", "piper", "sounddevice"],
    "mic": True,
}

import queue
import sys
import time

import numpy as np

import common
from _fsm import DialogManager
from common import say

MIC = "--mic" in sys.argv
STILL = "--still" in sys.argv
CALLER = ["Ich möchte einen Termin am Freitag um zehn Uhr.", "Ja, das ist richtig.", "Liegen meine Laborergebnisse schon vor?",
          "Nein danke, das war's."]
PROMPT = "Telefonat mit der Arztpraxis. Ich möchte einen Termin vereinbaren. Laborergebnis. Am Freitag."
times = []


def listen(pause=1.0, max_s=15.0) -> np.ndarray:
    """Mikrofon bis zur Sprechpause: alle 0,3 s Silero-VAD auf den Puffer (wie archive/termin/asr.py)."""
    import sounddevice as sd
    q = queue.Queue()
    buf = np.zeros(0, np.float32)
    say("[hört zu …]")
    with sd.InputStream(samplerate=common.SR, channels=1, dtype="float32", blocksize=common.SR // 10,
                        callback=lambda d, *_: q.put(d[:, 0].copy())):
        t0, last_vad = time.time(), 0.0
        while time.time() - t0 < max_s:
            buf = np.concatenate([buf, q.get()])
            if time.time() - last_vad < 0.3:
                continue
            last_vad = time.time()
            segs = common.vad(buf, min_silence_ms=int(pause * 1000))
            if segs and (len(buf) - segs[-1]["end"]) / common.SR > pause:
                return buf[segs[0]["start"]:segs[-1]["end"]]
    return buf


def assistant(lines):
    for s in lines:
        t = time.time()
        audio, sr = common.synth(s)
        dt = time.time() - t
        say(f"Assistent: {s}")
        say(f"   TTS {dt:.2f} s für {len(audio) / sr:.1f} s Audio")
        times[-1]["tts"] = times[-1].get("tts", 0) + dt
        if not STILL:
            common.play(audio, sr)


dm = DialogManager()
common.whisper("small")
common.synth("Hallo")                                    # Stimmen vorladen, damit die Messung fair ist
common.synth("Hallo", "de_DE-kerstin-low")
times.append({})
assistant(dm.start())

turn = 0
while not dm.ended:
    if MIC:
        audio = listen()
        said = "(Mikrofon)"
    else:
        if turn >= len(CALLER):
            break
        said = CALLER[turn]
        a, sr = common.synth(said, "de_DE-kerstin-low")
        audio = common.resample(a, sr)
        if not STILL:
            common.play(a, sr)
    turn += 1
    tm = {}
    t = time.time()
    text, segs, _ = common.transcribe(audio, initial_prompt=PROMPT)
    tm["asr"] = time.time() - t
    say(f"\nAnrufer gesagt : {said}\n        erkannt: {text}")
    t = time.time()
    lines = dm.handle(text)
    tm["nlu+dm"] = time.time() - t
    n = dm.last_nlu
    say(f"   NLU {sorted(n.intents)} ja={n.affirm} nein={n.deny} date={n.date} time={n.time}  "
        f"Zustand {dm.state}  [{tm['nlu+dm'] * 1000:.1f} ms]")
    times.append(tm)
    assistant(lines)

say("\nZeiten je Zug (s)      ASR    NLU+DM    TTS   bis zum ersten Ton ≈ ASR + NLU + TTS des 1. Satzes")
for i, tm in enumerate(times[1:], 1):
    say(f"  Zug {i}              {tm['asr']:5.2f}   {tm['nlu+dm']:6.4f}   {tm.get('tts') or 0:5.2f}")
say("Lesart: ASR dominiert die Latenz; Regex-NLU und FSM kosten Millisekunden. Ein kleines LLM statt Regex "
    "würde +0,5–1 s je Zug kosten (Wissenskarte Ast 3).")
