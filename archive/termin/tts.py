"""Sprachausgabe mit Piper (neuronales TTS, offline, ONNX).

Stimme wird einmal geladen; speak() blockiert bis zum Ende der Wiedergabe.
level() liefert die aktuelle Lautstärke 0..1 für die Mundbewegung des Avatars.
"""
import time
from pathlib import Path

import numpy as np
import sounddevice as sd

try:
    from piper_tts import PiperVoice, SynthesisConfig
except ImportError:                      # piper-tts < 1.4
    from piper import PiperVoice, SynthesisConfig

VOICE_DIRS = [Path.home() / ".greetmate" / "piper_voices", Path.home() / ".local/share/piper",
              Path(__file__).with_name("voices")]
DEFAULT_VOICE = "de_DE-thorsten-medium.onnx"
FRAME = 0.04                             # 40 ms pro Hüllkurvenwert


def find_voice(name: str | None) -> Path:
    if name and Path(name).expanduser().exists():
        return Path(name).expanduser()
    for d in VOICE_DIRS:
        p = d / (name or DEFAULT_VOICE)
        if p.exists():
            return p
    raise FileNotFoundError(f"Piper-Stimme {name or DEFAULT_VOICE} nicht gefunden in {VOICE_DIRS}")


class Speaker:
    def __init__(self, voice: str | None = None, rate: float = 1.0, enabled: bool = True):
        self.enabled = enabled
        self.voice = PiperVoice.load(str(find_voice(voice))) if enabled else None
        self.cfg = SynthesisConfig(length_scale=1.0 / rate)
        self._env = np.zeros(0)
        self._t0 = 0.0

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        chunks = list(self.voice.synthesize(text, syn_config=self.cfg))
        audio = np.concatenate([c.audio_float_array for c in chunks])
        return audio, chunks[0].sample_rate

    def speak(self, text: str):
        if not self.enabled:
            time.sleep(min(0.02 * len(text), 2))   # ohne TTS: Lesezeit simulieren
            return
        audio, sr = self.synthesize(text)
        n = int(sr * FRAME)
        env = np.sqrt(np.mean(audio[: len(audio) // n * n].reshape(-1, n) ** 2, axis=1))
        self._env = np.clip(env / (env.max() + 1e-6), 0, 1)
        self._t0 = time.time()
        sd.play(audio, sr)
        sd.wait()
        self._env = np.zeros(0)

    def level(self) -> float:
        i = int((time.time() - self._t0) / FRAME)
        return float(self._env[i]) if 0 <= i < len(self._env) else 0.0

    def stop(self):
        sd.stop()
