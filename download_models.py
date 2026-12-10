#!/usr/bin/env python3
"""Lädt die Modelle der Demos vorab; Vorhandenes wird übersprungen.

Aufruf:  .venv/bin/python download_models.py [basis|alle]      (Standard: alle)

Ziele sind die Orte, an denen die Demos suchen: ~/.cache/huggingface, ~/.cache/vosk und
voices/ (Piper). Die Modelle haben eigene Lizenzen; die beiden von audEERING sind
CC BY-NC-SA 4.0, also nur nicht-kommerziell nutzbar.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "demos"))
import common  # setzt auch die Download-Einstellungen (IPv4, kein Xet)  # noqa: E402

VOICES = ["de_DE-thorsten-medium", "de_DE-kerstin-low"]


def hf(repo, weights="model.safetensors"):
    from huggingface_hub import snapshot_download
    # nur ein Gewichtsformat – die Repos enthalten teils zusätzlich ONNX, OpenVINO, TensorFlow
    snapshot_download(repo, allow_patterns=["*.json", "*.txt", weights])


def whisper(size):
    from faster_whisper import download_model
    download_model(size)


def piper(name):
    try:
        common.voice_path(name)
    except FileNotFoundError:
        (ROOT / "voices").mkdir(exist_ok=True)
        subprocess.run([sys.executable, "-m", "piper.download_voices", "--download-dir", str(ROOT / "voices"), name],
                       check=True)
        common.voice_path(name)          # wirft, falls der Download nichts abgelegt hat


def vosk():
    from vosk import Model, SetLogLevel
    SetLogLevel(-1)
    Model(model_name="vosk-model-small-de-0.15")


def qwen():
    from huggingface_hub import hf_hub_download
    hf_hub_download("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf")


BASIS = [
    *[(f"Piper {v} (63 MB)", lambda v=v: piper(v)) for v in VOICES],
    ("Vosk small-de (45 MB)", vosk),
    ("Whisper tiny (75 MB)", lambda: whisper("tiny")),
    ("Whisper base (145 MB)", lambda: whisper("base")),
    ("Whisper small (484 MB)", lambda: whisper("small")),
    ("all-MiniLM-L6-v2 (91 MB)", lambda: hf("sentence-transformers/all-MiniLM-L6-v2")),
    ("multilingual-MiniLM-L12-v2 (471 MB)",
     lambda: hf("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")),
]
GROSS = [
    ("Whisper large-v3-turbo (1,6 GB)", lambda: whisper("large-v3-turbo")),
    ("Qwen2.5-1.5B-Instruct GGUF (1,1 GB)", qwen),
    ("wav2vec2 espeak-Phoneme (1,3 GB)", lambda: hf("facebook/wav2vec2-xlsr-53-espeak-cv-ft", "pytorch_model.bin")),
    ("audEERING Emotion (661 MB, nicht-kommerziell)",
     lambda: hf("audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim")),
    ("audEERING Alter/Geschlecht (1,3 GB, nicht-kommerziell)",
     lambda: hf("audeering/wav2vec2-large-robust-24-ft-age-gender")),
]


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "alle"
    if which not in ("basis", "alle"):
        sys.exit(__doc__)
    todo = BASIS + (GROSS if which == "alle" else [])
    failed = []
    for i, (name, load) in enumerate(todo, 1):
        common.say(f"[{i}/{len(todo)}] {name}")
        try:
            load()
        except Exception as e:           # ein toter Link soll die übrigen Downloads nicht verhindern
            common.say(f"   FEHLER: {type(e).__name__}: {e}")
            failed.append(name)
    if failed:
        sys.exit("Nicht geladen: " + ", ".join(failed) + "\nErneut aufrufen: .venv/bin/python download_models.py " + which)
    common.say("Alle Modelle vorhanden.")


if __name__ == "__main__":
    main()
