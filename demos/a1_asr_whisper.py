"""ASR mit faster-whisper: Audio → Text mit Segmenten, Zeiten und Konfidenz.

Whisper ist ein Encoder-Decoder-Transformer (OpenAI), faster-whisper die Neuimplementierung
auf CTranslate2: int8 auf der CPU, etwa 4× schneller als das Original. Die Demo zeigt die
Werte, auf denen später Konfidenz-Strategien aufbauen (avg_logprob, no_speech_prob,
Wortwahrscheinlichkeiten), und vergleicht die Modellgrößen tiny/base/small.
"""
META = {
    "title": "ASR: faster-whisper",
    "group": 1, "order": 1,
    "summary": "Spracherkennung offline auf der CPU. Transkribiert eine Aufnahme mit den Modellen "
               "tiny, base und small und zeigt je Segment Text, Zeit, avg_logprob und no_speech_prob, "
               "dazu Wörter mit Wahrscheinlichkeit. So sieht man, was größere Modelle bringen und "
               "welche Signale Whisper für Konfidenz-Entscheidungen liefert.",
    "technik": ["ASR", "Whisper", "CTranslate2", "int8", "beam search", "avg_logprob", "no_speech_prob"],
    "links": [("faster-whisper (GitHub)", "https://github.com/SYSTRAN/faster-whisper"),
              ("Whisper-Paper: Robust Speech Recognition via Large-Scale Weak Supervision",
               "https://arxiv.org/abs/2212.04356")],
    "requires": ["faster_whisper"],
    "mic": True,
    "download": "tiny ~75 MB, base ~145 MB (small ist meist schon im Cache)",
}

import sys
import time

import common
from common import say

audio, src = common.audio_from_args("stockend")
say(f"Quelle: {src}  ({len(audio) / common.SR:.1f} s)\n")

for size in ("tiny", "base", "small"):
    model = common.whisper(size)
    t = time.time()
    segs, info = model.transcribe(audio, language="de", beam_size=5, temperature=0.0, word_timestamps=True,
                                  condition_on_previous_text=False)
    segs = list(segs)
    dt = time.time() - t
    say(f"=== {size}: {dt:.2f} s Rechenzeit (Echtzeitfaktor {dt / (len(audio) / common.SR):.2f})")
    for s in segs:
        say(f"  [{s.start:5.2f}–{s.end:5.2f}] {s.text.strip()}")
        say(f"     avg_logprob={s.avg_logprob:.2f}  no_speech_prob={s.no_speech_prob:.2f}")
        say("     Wörter: " + "  ".join(f"{w.word.strip()}({w.probability:.2f})" for w in s.words))
    say("")

say("Lesehilfe: avg_logprob nahe 0 = sicher, unter etwa -0.8 = unsicher; "
    "no_speech_prob hoch = vermutlich gar keine Sprache.")
