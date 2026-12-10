"""Gemeinsame Hilfen für alle Demos: Pfade, Testaudio, Mikrofon, Wiedergabe, Modelle laden.

Jede Demo ist ein eigenständiges Skript in demos/ und wird vom Launcher (app.py) als
eigener Prozess gestartet. Damit die Demos trotzdem kurz bleiben, liegt hier alles, was
mehrere brauchen. Begriffe:
  * ASR  – automatic speech recognition (hier faster-whisper, Vosk)
  * VAD  – voice activity detection (Silero-VAD, in faster-whisper enthalten)
  * TTS  – text to speech (Piper)
Alle Modelle laufen offline; beim ersten Aufruf werden fehlende einmalig geladen.
"""
from __future__ import annotations

import os
import sys
import wave
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")   # Xet-Downloads hingen hier an Locks; klassischer HTTP-Download ist stabil
import _ipv4  # noqa: F401  – IPv6 hier nicht geroutet; ohne das hängen Hub-Downloads (siehe _ipv4.py)

ROOT = Path(__file__).resolve().parent.parent   # Projektordner sprachdemos/
DATA = ROOT / "data"            # erzeugte Testaufnahmen, trainierte Mini-Modelle
DATA.mkdir(exist_ok=True)
SR = 16000                      # Whisper, Vosk, Silero und wav2vec2 erwarten 16 kHz mono

# Piper-Stimmen: gleiche Suchreihenfolge wie im Prototyp archive/termin/tts.py
VOICE_DIRS = [Path.home() / ".greetmate/piper_voices", Path.home() / ".local/share/piper",
              ROOT / "voices"]


def say(*parts):
    """print mit sofortigem flush – der Launcher liest stdout zeilenweise mit."""
    print(*parts, flush=True)


# ---------------------------------------------------------------- Audio-Dateien

def read_wav(path) -> np.ndarray:
    """Liest eine Datei als 16-kHz-mono-float32 (beliebige Formate über PyAV)."""
    from faster_whisper import decode_audio
    return decode_audio(str(path), sampling_rate=SR)


def write_wav(path, audio: np.ndarray, sr: int = SR):
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def resample(audio: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    """Lineare Interpolation – für Sprache auf 16 kHz ausreichend, ohne scipy-Abhängigkeit."""
    if sr_in == sr_out:
        return audio.astype(np.float32)
    n = int(len(audio) * sr_out / sr_in)
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


# ---------------------------------------------------------------- TTS (Piper)

def voice_path(name: str = "de_DE-thorsten-medium") -> Path:
    for d in VOICE_DIRS:
        p = d / f"{name}.onnx"
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Piper-Stimme {name} nicht gefunden in {[str(d) for d in VOICE_DIRS]}.\n"
        f"Laden: .venv/bin/python -m piper.download_voices --download-dir voices {name}")


_voices = {}


def synth(text: str, voice: str = "de_DE-thorsten-medium", rate: float = 1.0):
    """Piper → (float32-Audio, Abtastrate der Stimme)."""
    try:
        from piper_tts import PiperVoice, SynthesisConfig
    except ImportError:                          # piper-tts < 1.4
        from piper import PiperVoice, SynthesisConfig
    if voice not in _voices:
        _voices[voice] = PiperVoice.load(str(voice_path(voice)))
    v = _voices[voice]
    chunks = list(v.synthesize(text, syn_config=SynthesisConfig(length_scale=1 / rate)))
    return np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32), chunks[0].sample_rate


def speak(text: str, voice: str = "de_DE-thorsten-medium", rate: float = 1.0):
    audio, sr = synth(text, voice, rate)
    play(audio, sr)


def play(audio: np.ndarray, sr: int = SR):
    try:
        import sounddevice as sd
        sd.play(audio, sr)
        sd.wait()
    except Exception as e:                      # kein Audiogerät → Demo läuft trotzdem
        say(f"(Wiedergabe nicht möglich: {e})")


# ---------------------------------------------------------------- Testsätze

# Feste Testsätze: synthetisch erzeugt, damit jede Demo ohne Mikrofon reproduzierbar läuft.
# "stockend" imitiert langsame Sprecher mit Pausen und Füllwörtern (Wissenskarte Ast 7):
# "..." wird zu einer echten Pause aus PAUSES (Piper selbst macht an "..." kaum eine Pause).
SAMPLES = {
    "termin":   ("Ich möchte einen Termin am fünfzehnten Dezember um zehn Uhr.", "de_DE-thorsten-medium", 1.0),
    "absagen":  ("Ich kann meinen Termin am Montag leider nicht wahrnehmen.", "de_DE-kerstin-low", 1.0),
    "stockend": ("Ähm... ich... ich möchte... einen Termin... vielleicht am Freitag.", "de_DE-kerstin-low", 0.75),
    "labor":    ("Liegen meine Laborergebnisse schon vor?", "de_DE-thorsten-medium", 1.0),
    "kind":     ("Oma.", "de_DE-kerstin-low", 0.9),
    "kind2":    ("Ähm... Nudeln... lecker.", "de_DE-kerstin-low", 0.85),
    "schoen":   ("Heute war schön. Ich habe mit Lena gespielt.", "de_DE-kerstin-low", 0.9),
}


PAUSES = [0.6, 1.1, 0.9, 1.3, 0.7]            # s; fest, damit die Testaufnahmen reproduzierbar sind


def sample(name: str = "termin") -> Path:
    """Pfad einer Testaufnahme in data/; wird beim ersten Mal mit Piper erzeugt.
    Vor und nach dem Satz 0,5 s Stille, damit VAD-Demos etwas zu schneiden haben."""
    p = DATA / f"sample_{name}.wav"
    if not p.exists():
        text, voice, rate = SAMPLES[name]
        parts = []
        for i, chunk in enumerate(c.strip() for c in text.split("...") if c.strip()):
            if i:
                parts.append(np.zeros(int(PAUSES[(i - 1) % len(PAUSES)] * SR), np.float32))
            a, sr = synth(chunk, voice, rate)
            parts.append(resample(a, sr))
        pad = np.zeros(SR // 2, np.float32)
        write_wav(p, np.concatenate([pad, *parts, pad]))
    return p


def sample_text(name: str) -> str:
    return SAMPLES[name][0]


def sample_pauses(name: str) -> list[float]:
    """Die eingebauten Pausen (s) einer Testaufnahme – Sollwerte für VAD-/Latenz-Demos."""
    n = SAMPLES[name][0].count("...")
    return [PAUSES[i % len(PAUSES)] for i in range(n)]


# ---------------------------------------------------------------- Mikrofon

def record(seconds: float = 4.0) -> np.ndarray:
    """Feste Dauer vom Standardmikrofon aufnehmen (16 kHz mono)."""
    import sounddevice as sd
    say(f"[Mikrofon] Aufnahme {seconds:.0f} s – jetzt sprechen …")
    a = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    say("   Aufnahme beendet.")
    return a[:, 0]


def audio_from_args(default_sample: str = "termin") -> tuple[np.ndarray, str]:
    """Gemeinsame Konvention für Audio-Demos:
       (ohne Argument) Testaufnahme · --mic Mikrofon 4 s · <datei> eigene Datei.
    Liefert (Audio, Beschreibung)."""
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if "--mic" in sys.argv:
        return record(4.0), "Mikrofon"
    if args:
        return read_wav(args[0]), args[0]
    p = sample(default_sample)
    return read_wav(p), f"Testaufnahme „{sample_text(default_sample)}“"


# ---------------------------------------------------------------- Whisper

_whisper = {}


def whisper(size: str = "small"):
    """faster-whisper auf CPU mit int8 – erst aus dem Cache, sonst herunterladen."""
    from faster_whisper import WhisperModel
    if size not in _whisper:
        say(f"Lade Whisper '{size}' (CPU, int8) …")
        try:
            _whisper[size] = WhisperModel(size, device="cpu", compute_type="int8", local_files_only=True)
        except Exception:
            _whisper[size] = WhisperModel(size, device="cpu", compute_type="int8")
    return _whisper[size]


def transcribe(audio, size="small", **kw):
    """Whisper mit den im Prototyp gemessenen Einstellungen (temperature=0 spart ~2/3 Zeit)."""
    opts = dict(language="de", beam_size=5, temperature=0.0, condition_on_previous_text=False)
    opts.update(kw)
    segs, info = whisper(size).transcribe(audio, **opts)
    segs = list(segs)
    return " ".join(s.text.strip() for s in segs).strip(), segs, info


# ---------------------------------------------------------------- VAD

def vad(audio, min_silence_ms=800, threshold=0.5, pad_ms=200):
    """Silero-VAD → Liste {'start','end'} in Samples."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    return get_speech_timestamps(audio, VadOptions(threshold=threshold, min_silence_duration_ms=min_silence_ms,
                                                   speech_pad_ms=pad_ms))


def need(*modules):
    """Bricht mit einer verständlichen Meldung ab, wenn ein optionales Paket fehlt."""
    import importlib.util
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if missing:
        say(f"Fehlende Pakete: {', '.join(missing)}")
        say(f"Installieren: {sys.executable} -m pip install {' '.join(missing)}")
        sys.exit(2)


os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
