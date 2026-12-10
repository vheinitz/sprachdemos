"""TTS mit Piper: Text → Sprache, offline, mit Stimmenwahl, Tempo und Hüllkurve.

Piper (Rhasspy/OHF) ist ein VITS-Modell, exportiert nach ONNX: Text → Phoneme (espeak-ng)
→ Audio in einem Schritt. Eine Stimme = .onnx + .onnx.json, 20–110 MB, Echtzeitfaktor auf
der CPU meist deutlich unter 0,2. length_scale > 1 spricht langsamer (wichtig für den
Sprechtrainer: langsame, klare Fragen). Die Hüllkurve (RMS je 40 ms) treibt im Prototyp den
Mund des Avatars.
"""
META = {
    "title": "TTS: Piper",
    "group": 1, "order": 3,
    "summary": "Neuronale Sprachausgabe offline. Alle gefundenen Piper-Stimmen wählbar, Tempo per "
               "length_scale, Anzeige von Synthesezeit, Audiodauer und Echtzeitfaktor sowie der "
               "Lautstärke-Hüllkurve, mit der im Prototyp der Avatar-Mund bewegt wird.",
    "technik": ["TTS", "Piper", "VITS", "ONNX", "espeak-ng", "length_scale", "Echtzeitfaktor"],
    "links": [("Piper (GitHub, rhasspy)", "https://github.com/rhasspy/piper"),
              ("Piper-Stimmen auf Hugging Face", "https://huggingface.co/rhasspy/piper-voices"),
              ("VITS-Paper (Kim et al. 2021)", "https://arxiv.org/abs/2106.06103")],
    "requires": ["piper", "sounddevice"],
    "gui": True,
}

import sys
import time
import tkinter as tk
from tkinter import ttk

import numpy as np

import common

voices = sorted({p.stem for d in common.VOICE_DIRS if d.exists() for p in d.glob("*.onnx")})
if not voices:
    print("Keine Piper-Stimme gefunden. Siehe common.voice_path().")
    sys.exit(1)

root = tk.Tk()
root.title("Piper TTS")
frm = ttk.Frame(root, padding=8)
frm.pack(fill="both", expand=True)
txt = tk.Text(frm, height=4, width=90, font=("TkDefaultFont", 12), wrap="word")
txt.insert("1.0", "Hallo! Wen hast du heute in der Schule gesehen? Ich habe Zeit, du kannst in Ruhe antworten.")
txt.pack(fill="x")
row = ttk.Frame(frm)
row.pack(fill="x", pady=6)
ttk.Label(row, text="Stimme:").pack(side="left")
voice = tk.StringVar(value="de_DE-thorsten-medium" if "de_DE-thorsten-medium" in voices else voices[0])
ttk.Combobox(row, textvariable=voice, values=voices, width=28, state="readonly").pack(side="left", padx=4)
ttk.Label(row, text="Tempo (1/length_scale):").pack(side="left", padx=(16, 0))
rate = tk.DoubleVar(value=1.0)
tk.Scale(row, from_=0.5, to=1.6, resolution=0.05, orient="horizontal", variable=rate, length=200).pack(side="left")
ttk.Button(row, text="Sprechen", command=lambda: run(play=True)).pack(side="left", padx=8)
ttk.Button(row, text="Nur synthetisieren", command=lambda: run(play=False)).pack(side="left")
cv = tk.Canvas(frm, width=900, height=200, bg="white")
cv.pack(fill="both", expand=True)
info = ttk.Label(frm, font=("TkDefaultFont", 11))
info.pack(anchor="w", pady=4)


def run(play: bool):
    text = txt.get("1.0", "end").strip()
    t = time.time()
    audio, sr = common.synth(text, voice.get(), rate.get())
    dt = time.time() - t
    dur = len(audio) / sr
    # Hüllkurve wie in archive/termin/tts.py: RMS je 40 ms, normiert 0..1
    n = int(sr * 0.04)
    env = np.sqrt(np.mean(audio[: len(audio) // n * n].reshape(-1, n) ** 2, axis=1))
    env = env / (env.max() + 1e-9)
    cv.delete("all")
    w, h = cv.winfo_width() or 900, cv.winfo_height() or 200
    bw = w / max(1, len(env))
    for i, e in enumerate(env):
        cv.create_rectangle(i * bw, h - e * (h - 20), (i + 1) * bw, h, fill="#2b6cb0", outline="")
    cv.create_text(6, 10, anchor="w", text="Hüllkurve (RMS je 40 ms) = Mundöffnung des Avatars", fill="#666")
    info.configure(text=f"Stimme {voice.get()} · {sr} Hz · Audio {dur:.2f} s · Synthese {dt:.2f} s · "
                        f"Echtzeitfaktor {dt / dur:.3f}  (1. Aufruf enthält das Laden der Stimme)")
    print(f"{voice.get()}: Synthese {dt:.2f} s für {dur:.2f} s Audio, RTF {dt / dur:.3f}", flush=True)
    if play:
        root.after(10, lambda: common.play(audio, sr))


if "--smoke" in sys.argv:
    root.withdraw()
    root.after(200, lambda: (run(play=False), print("smoke ok"), root.destroy()))
root.mainloop()
