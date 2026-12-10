"""VAD mit Silero: Wo in der Aufnahme wird gesprochen? Wellenform + Sprachsegmente.

Silero-VAD ist ein kleines neuronales Netz (~2 MB, ONNX), das für 32-ms-Fenster eine
Sprachwahrscheinlichkeit liefert. Daraus werden mit drei Parametern Segmente:
  threshold        – ab welcher Wahrscheinlichkeit „Sprache“ gilt
  min_silence_ms   – so lange muss Stille dauern, bis ein Segment endet (= Endpointing)
  speech_pad_ms    – Rand, der an jedes Segment angehängt wird
Mit den Schiebereglern sieht man sofort, warum 800 ms bei stockenden Sprechern Sätze
zerschneidet (Wissenskarte Ast 7) und warum der Sprechtrainer längere Pausen braucht.
"""
META = {
    "title": "VAD: Silero, Endpointing",
    "group": 1, "order": 2,
    "summary": "Voice Activity Detection: zeigt Wellenform, Sprachwahrscheinlichkeit und die daraus "
               "geschnittenen Segmente. Schieberegler für threshold, min_silence (Endpointing-Pause) "
               "und padding – bei der stockenden Testaufnahme zerfällt der Satz bei 300–800 ms in "
               "Stücke, bei 1,5–2 s bleibt er ganz.",
    "technik": ["VAD", "Silero", "Endpointing", "min_silence_duration_ms", "ONNX"],
    "links": [("Silero VAD (GitHub)", "https://github.com/snakers4/silero-vad"),
              ("faster-whisper vad.py", "https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/vad.py")],
    "requires": ["faster_whisper"],
    "mic": True, "gui": True,
}

import sys
import tkinter as tk
from tkinter import ttk

import numpy as np

import common
from faster_whisper.vad import SileroVADModel, get_vad_model

audio, src = common.audio_from_args("stockend")
SR = common.SR

# Frame-Wahrscheinlichkeiten einmal berechnen (für die Kurve); Segmente bei jeder Reglerbewegung neu
model = get_vad_model()
WIN = 512                                   # Silero arbeitet mit 512 Samples = 32 ms bei 16 kHz
padded = np.pad(audio, (0, WIN - len(audio) % WIN))
probs = np.asarray(model(padded)).reshape(-1) if isinstance(model, SileroVADModel) else None

root = tk.Tk()
root.title(f"Silero-VAD – {src}")
cv = tk.Canvas(root, width=1100, height=320, bg="white")
cv.pack(fill="both", expand=True)
ctl = ttk.Frame(root, padding=6)
ctl.pack(fill="x")
info = ttk.Label(root, padding=6, font=("TkDefaultFont", 11))
info.pack(fill="x")

vars_ = {}
for name, lo, hi, val, res in (("threshold", 0.1, 0.9, 0.5, 0.05), ("min_silence_ms", 100, 3000, 800, 50),
                               ("speech_pad_ms", 0, 500, 200, 10)):
    f = ttk.Frame(ctl)
    f.pack(side="left", padx=12)
    ttk.Label(f, text=name).pack(anchor="w")
    v = tk.DoubleVar(value=val)
    tk.Scale(f, from_=lo, to=hi, resolution=res, orient="horizontal", length=260, variable=v,
             command=lambda *_: redraw()).pack()
    vars_[name] = v
ttk.Button(ctl, text="Segmente anhören", command=lambda: play_segments()).pack(side="left", padx=12)

segments = []


def redraw():
    global segments
    segments = common.vad(audio, min_silence_ms=int(vars_["min_silence_ms"].get()),
                          threshold=vars_["threshold"].get(), pad_ms=int(vars_["speech_pad_ms"].get()))
    cv.delete("all")
    w, h = cv.winfo_width() or 1100, cv.winfo_height() or 320
    n = len(audio)
    x = lambda i: i / n * w
    for s in segments:                                      # Segmente als Hintergrund
        cv.create_rectangle(x(s["start"]), 0, x(s["end"]), h, fill="#d3f9d8", outline="")
    step = max(1, n // w)                                   # Wellenform (Hüllkurve je Pixel)
    env = np.abs(audio[: n // step * step]).reshape(-1, step).max(axis=1)
    mid = h * 0.45
    for i, a in enumerate(env):
        cv.create_line(i * step / n * w, mid - a * h * 0.4, i * step / n * w, mid + a * h * 0.4, fill="#495057")
    if probs is not None:                                   # Sprachwahrscheinlichkeit
        pts = []
        for i, p in enumerate(probs):
            pts += [x(i * WIN), h - 10 - p * (h * 0.3)]
        cv.create_line(*pts, fill="#e8590c", width=2)
        yt = h - 10 - vars_["threshold"].get() * (h * 0.3)
        cv.create_line(0, yt, w, yt, fill="#e8590c", dash=(4, 3))
        cv.create_text(6, yt - 8, anchor="w", text="threshold", fill="#e8590c")
    for t in range(int(n / SR) + 1):                        # Zeitachse
        cv.create_text(x(t * SR), 10, text=f"{t}s", fill="#868e96")
    info.configure(text=f"{len(segments)} Segment(e): " + "   ".join(
        f"{s['start'] / SR:.2f}–{s['end'] / SR:.2f} s" for s in segments) +
        "      grün = Sprache, orange = Sprachwahrscheinlichkeit je 32 ms")


def play_segments():
    for s in segments:
        common.play(audio[s["start"]:s["end"]])


root.after(100, redraw)
cv.bind("<Configure>", lambda e: redraw())
if "--smoke" in sys.argv:                 # Selbsttest ohne sichtbares Fenster (siehe README)
    root.withdraw()
    root.after(1500, lambda: (print(f"smoke ok: {len(segments)} Segmente"), root.destroy()))
root.mainloop()
