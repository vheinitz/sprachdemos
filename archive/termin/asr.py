"""Spracherkennung: Mikrofon → Silero-VAD → faster-whisper (aus ../whisper/live.py).

Listener liefert pro Äußerung einen Text an on_final(text). Während der Assistent
spricht, wird er mit pause() taub geschaltet (Halbduplex) – sonst hört Whisper die
eigene Sprachausgabe aus dem Lautsprecher und antwortet sich selbst.
"""
import queue
import re
import sys
import threading
import time

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps

SR = 16000
BLOCK = SR // 10
VAD_EVERY = 0.3

# Fachwörter als Kontext: Whisper schreibt sie dann zuverlässiger richtig
DOMAIN_PROMPT = ("Telefonat mit der Arztpraxis. Ich möchte einen Termin vereinbaren. "
                 "Ich möchte meinen Termin ändern. Laborergebnis. Am 15. Dezember. Nächsten Montag.")

# Typische Whisper-Halluzinationen bei Rauschen (aus Untertitel-Trainingsdaten)
HALLUCINATIONS = re.compile(
    r"untertitel|zdf|vielen dank fürs zuschauen|danke fürs zuschauen|abonniert|"
    r"copyright|swr|bis zum nächsten mal", re.IGNORECASE)


class Listener:
    def __init__(self, model="small", lang="de", device=None, vad=0.5, pause_s=0.8,
                 on_final=None, on_partial=None, on_level=None, on_busy=None, partial_every=1.0):
        self.lang, self.device = lang, device
        self.on_final = on_final or (lambda t: None)
        self.on_partial = on_partial or (lambda t: None)
        self.on_level = on_level or (lambda db: None)
        self.on_busy = on_busy or (lambda b: None)     # True während Whisper rechnet
        self.partial_every = partial_every
        self.vad_opts = VadOptions(threshold=vad, min_silence_duration_ms=int(pause_s * 1000),
                                   speech_pad_ms=200)
        try:   # offline zuerst
            self.model = WhisperModel(model, device="cpu", compute_type="int8", local_files_only=True)
        except Exception:
            print(f"Whisper-Modell '{model}' nicht im Cache – lade herunter ...", file=sys.stderr)
            self.model = WhisperModel(model, device="cpu", compute_type="int8")
        self.q = queue.Queue()
        self.paused = threading.Event()
        self.paused.set()                 # erst nach resume() zuhören
        self.stopped = threading.Event()
        self.stream = None

    def transcribe(self, audio, fast=False) -> str:
        segs, _ = self.model.transcribe(
            audio, language=self.lang, beam_size=1 if fast else 5,
            temperature=0.0,              # kein Fallback: siehe ../mixed/live.py (3,1 s → 0,85 s)
            condition_on_previous_text=False, initial_prompt=DOMAIN_PROMPT,
            without_timestamps=True)
        text = " ".join(s.text.strip() for s in segs).strip()
        return "" if HALLUCINATIONS.search(text) else text

    # ---------------------------------------------------------------- Steuerung
    def start(self):
        def cb(indata, frames, t, st):
            if not self.paused.is_set():
                self.q.put(indata[:, 0].copy())
        self.stream = sd.InputStream(samplerate=SR, blocksize=BLOCK, channels=1, dtype="float32",
                                     device=self.device, callback=cb)
        self.stream.start()
        threading.Thread(target=self._loop, daemon=True).start()

    def pause(self):
        self.paused.set()

    def resume(self):
        with self.q.mutex:
            self.q.queue.clear()          # Reste aus der Sprechphase verwerfen
        self.q.put("reset")
        self.paused.clear()

    def stop(self):
        self.stopped.set()
        self.paused.set()
        if self.stream:
            self.stream.stop()
            self.stream.close()

    # ---------------------------------------------------------------- Schleife
    def _loop(self):
        buf = np.zeros(0, dtype=np.float32)
        last_vad = last_partial = 0.0
        while not self.stopped.is_set():
            try:
                chunk = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            if isinstance(chunk, str):    # "reset" nach resume()
                buf = np.zeros(0, dtype=np.float32)
                self.on_partial("")
                continue
            buf = np.concatenate([buf, chunk])
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            self.on_level(20 * np.log10(rms) if rms > 0 else -99.0)

            now = time.time()
            if now - last_vad < VAD_EVERY or self.q.qsize() > 3:
                continue
            last_vad = now
            ts = get_speech_timestamps(buf, self.vad_opts, sampling_rate=SR)
            if not ts:
                buf = buf[-SR:]
                continue
            start, end = ts[0]["start"], ts[-1]["end"]
            if (len(buf) - end) / SR >= self.vad_opts.min_silence_duration_ms / 1000 or (end - start) / SR > 20:
                self.on_busy(True)
                text = self.transcribe(buf[start:end])
                self.on_busy(False)
                buf = buf[end:]
                self.on_partial("")
                if text and not self.paused.is_set():
                    self.on_final(text)
            elif self.partial_every and now - last_partial >= self.partial_every:
                self.on_partial(self.transcribe(buf[start:], fast=True))
                last_partial = time.time()
