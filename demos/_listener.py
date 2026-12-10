"""Streamender Listener für die Sprechtrainer-Demos: wartet beliebig lange auf Sprache.

Unterschied zu archive/termin/asr.py: Dort beendet eine feste Pause (0,8 s) die Äußerung,
und Warten ohne Sprache ist kein Thema. Hier sind zwei Zeiten getrennt:
  * Wartezeit bis zum Antwortbeginn – unbegrenzt (oder bis stop/max_wait),
    gemessen als Antwortlatenz (response latency) = erster VAD-Sprachbeginn.
  * Endpointing-Pause – so lange Stille beendet die Äußerung (Standard 1,5 s,
    für langsam antwortende Kinder eher 1,5–2 s statt 0,8 s).
Quelle ist das Mikrofon oder ein Array, das in Echtzeit (bzw. beschleunigt) eingespeist wird –
so laufen die Demos auch ohne Mikrofon reproduzierbar.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np

import common

SR = common.SR
BLOCK = SR // 10            # 100 ms
VAD_EVERY = 0.3             # s zwischen VAD-Läufen – Kompromiss Reaktionszeit/CPU


@dataclass
class Utterance:
    audio: np.ndarray                 # nur die Äußerung (mit etwas Rand)
    latency_s: float | None           # Start des Zuhörens → erster Sprachbeginn
    duration_s: float                 # Sprechdauer erster Beginn → letztes Ende
    pauses_s: list = field(default_factory=list)   # Pausen innerhalb der Äußerung
    speech_s: float = 0.0             # reine Sprechzeit (Summe der VAD-Segmente)


class Listener:
    def __init__(self, pause_s: float = 1.5, threshold: float = 0.5, on_onset=None, on_level=None):
        self.pause_s = pause_s
        self.threshold = threshold
        self.on_onset = on_onset      # Callback(latency_s) beim ersten Sprachbeginn
        self.on_level = on_level      # Callback(dBFS) je Block, für Pegelanzeigen
        self.speech_started = False

    def _blocks(self, source, speed, stop):
        """Generator über 100-ms-Blöcke aus Mikrofon oder Array."""
        if source is None:
            import sounddevice as sd
            q: queue.Queue = queue.Queue()
            with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=BLOCK,
                                callback=lambda d, f, t, s: q.put(d[:, 0].copy())):
                while not stop.is_set():
                    try:
                        yield q.get(timeout=0.2)
                    except queue.Empty:
                        continue
        else:
            for i in range(0, len(source), BLOCK):
                if stop.is_set():
                    return
                if speed:
                    time.sleep(BLOCK / SR / speed)
                yield source[i:i + BLOCK]
            # nach dem Array Stille nachschieben, damit das Endpointing greift
            for _ in range(int(self.pause_s * 10) + 5):
                yield np.zeros(BLOCK, np.float32)

    def listen(self, source: np.ndarray | None = None, speed: float = 1.0, stop: threading.Event | None = None,
               max_wait_s: float | None = None) -> Utterance | None:
        """Blockiert bis zum Ende einer Äußerung. None bei stop/max_wait ohne Sprache."""
        stop = stop or threading.Event()
        self.speech_started = False
        buf = np.zeros(0, np.float32)
        offset = 0                     # Samples, die vorn schon verworfen wurden (für die Latenz)
        last_vad = 0.0
        heard = 0                      # verarbeitete Samples = Zuhörzeit
        for blk in self._blocks(source, speed, stop):
            buf = np.concatenate([buf, blk])
            heard += len(blk)
            if self.on_level:
                self.on_level(20 * np.log10(np.sqrt(np.mean(blk ** 2)) + 1e-9))
            if max_wait_s and not self.speech_started and heard / SR > max_wait_s:
                return None
            if heard / SR - last_vad < VAD_EVERY:
                continue
            last_vad = heard / SR
            segs = common.vad(buf, min_silence_ms=int(self.pause_s * 1000), threshold=self.threshold, pad_ms=100)
            if not segs:
                if len(buf) > SR:      # ohne Sprache nur die letzte Sekunde behalten
                    offset += len(buf) - SR
                    buf = buf[-SR:]
                continue
            if not self.speech_started:
                self.speech_started = True
                if self.on_onset:
                    self.on_onset((offset + segs[0]["start"]) / SR)
            if (len(buf) - segs[-1]["end"]) / SR >= self.pause_s:
                return self._result(buf, offset)
        return self._result(buf, offset) if self.speech_started else None

    def _result(self, buf, offset) -> Utterance:
        # feinere Segmente (300 ms) für Pausen und Sprechzeit innerhalb der Äußerung
        segs = common.vad(buf, min_silence_ms=300, threshold=self.threshold, pad_ms=30)
        if not segs:
            segs = common.vad(buf, min_silence_ms=int(self.pause_s * 1000), threshold=self.threshold)
        start, end = segs[0]["start"], segs[-1]["end"]
        pauses = [(b["start"] - a["end"]) / SR for a, b in zip(segs, segs[1:])]
        return Utterance(audio=buf[max(0, start - SR // 10):end + SR // 10], latency_s=(offset + start) / SR,
                         duration_s=(end - start) / SR, pauses_s=pauses,
                         speech_s=sum(s["end"] - s["start"] for s in segs) / SR)


def with_silence(audio: np.ndarray, before_s: float) -> np.ndarray:
    """Testaufnahme mit vorgeschalteter Stille – simuliert ein Kind, das erst nachdenkt."""
    return np.concatenate([np.zeros(int(before_s * SR), np.float32), audio])


def sim_answer(text: str, voice: str = "de_DE-thorsten-medium", rate: float = 0.9, pause_s: float = 0.7) -> np.ndarray:
    """Synthetische Antwort für Demos ohne Mikrofon; "..." wird zu einer echten Pause.
    Thorsten statt Kerstin, weil Whisper die Kerstin-Einzelwörter kaum erkennt („Oma.“ → „So.“) –
    eine echte Kinderstimme ist noch schwieriger, siehe Demo Konfidenz."""
    import hashlib
    p = common.DATA / f"sim_{hashlib.md5(f'{text}|{voice}|{rate}|{pause_s}'.encode()).hexdigest()[:10]}.wav"
    if p.exists():
        return common.read_wav(p)
    parts = []
    for i, chunk in enumerate(c.strip() for c in text.split("...") if c.strip()):
        if i:
            parts.append(np.zeros(int(pause_s * SR), np.float32))
        a, sr = common.synth(chunk, voice, rate)
        parts.append(common.resample(a, sr))
    pad = np.zeros(SR // 2, np.float32)
    audio = np.concatenate([pad, *parts, pad])
    common.write_wav(p, audio)
    return audio
