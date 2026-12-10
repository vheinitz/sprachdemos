"""Adaptive Endpointing-Pause: fest 800 ms vs. an den Sprecher angepasst (bis 1,5–2 s).

Endpointing = Entscheidung, wann eine Äußerung zu Ende ist. Eine feste Pause (Prototyp
termin: 0,8 s) passt für flüssige Sprecher, zerschneidet aber stockende Sätze: Der
Dialog antwortet mitten in den Satz hinein. Eine längere feste Pause macht dagegen jede
Antwort für alle langsamer. Adaptiv heißt: Die Schwelle wächst mit dem, was man von diesem
Sprecher schon gehört hat – hier zwei einfache, erklärbare Regeln:
  1. jede Pause innerhalb der Äußerung erhöht die Schwelle um STEP (stockender Sprecher)
  2. die Schwelle ist mindestens FACTOR × längste bisher beobachtete Pause
begrenzt auf [BASE, MAX]. Preis: Am Satzende wartet das System länger (= Schwelle).

Die Demo spielt das für die Testaufnahme „stockend“ (Sollpausen bekannt) oder eine eigene
Aufnahme durch und zeichnet, wo jede Variante schneiden würde.
"""
META = {
    "title": "Adaptive Endpointing-Pause",
    "group": 7, "order": 2,
    "summary": "Vergleicht auf einer Zeitachse feste Endpointing-Pause (800 ms) und eine adaptive Schwelle, "
               "die mit den beobachteten Pausen des Sprechers wächst (bis 1,5–2 s). Bei der stockenden "
               "Testaufnahme zerschneidet 800 ms den Satz in Stücke, adaptiv bleibt er ganz – dafür wartet "
               "das System am Ende länger. Regler für Basis, Maximum, Schritt und Faktor.",
    "technik": ["Endpointing", "end-of-utterance detection", "VAD", "adaptive Schwelle", "turn-taking"],
    "links": [("Silero VAD", "https://github.com/snakers4/silero-vad")],
    "search": ["adaptive endpointing speech recognition", "end-of-turn detection spoken dialogue"],
    "requires": ["faster_whisper"],
    "mic": True, "gui": True,
}

import sys
import tkinter as tk
from tkinter import ttk

import numpy as np

import common

SR = common.SR
if "--mic" in sys.argv:
    audio, src = common.record(8.0), "Mikrofon (8 s)"
    soll = None
else:
    audio, src = common.audio_from_args("stockend")
    soll = common.sample_pauses("stockend") if "Testaufnahme" in src else None

# Feine VAD-Segmente (100 ms Mindeststille): daraus die einzelnen Pausen
fine = common.vad(audio, min_silence_ms=100, pad_ms=30)
pauses = [((a["end"]) / SR, (b["start"]) / SR) for a, b in zip(fine, fine[1:])]   # (von, bis) in s


def simulate(base, mx, step, factor, adaptive):
    """Geht die Pausen der Reihe nach durch wie ein streamendes System.
    Liefert Schnitte [(Zeitpunkt, Schwelle)] und den Schwellenverlauf."""
    thr, cuts, hist, longest, n = base, [], [], 0.0, 0
    for a, b in pauses:
        p = b - a
        hist.append((a, thr))
        if p >= thr:
            cuts.append((a + thr, thr))              # nach thr Sekunden Stille wird geschnitten
            thr, longest, n = base, 0.0, 0           # neue Äußerung: wieder bei der Basis anfangen
            if not adaptive:
                continue
        elif adaptive:
            n += 1
            longest = max(longest, p)
            thr = min(mx, max(base + step * n, factor * longest))
    end = fine[-1]["end"] / SR if fine else len(audio) / SR
    hist.append((end, thr))
    return cuts, hist, end + thr


root = tk.Tk()
root.title(f"Adaptive Endpointing-Pause – {src}")
cv = tk.Canvas(root, width=1150, height=380, bg="white")
cv.pack(fill="both", expand=True)
ctl = ttk.Frame(root, padding=6)
ctl.pack(fill="x")
info = tk.Text(root, height=6, font=("TkDefaultFont", 10), relief="flat", bg="#f8f9fa")
info.pack(fill="x")
V = {}
for name, lo, hi, val, res in (("BASE s", 0.3, 1.5, 0.8, 0.05), ("MAX s", 0.8, 3.0, 2.0, 0.1),
                               ("STEP s", 0.0, 1.0, 0.5, 0.05), ("FACTOR", 1.0, 2.0, 1.3, 0.05)):
    f = ttk.Frame(ctl)
    f.pack(side="left", padx=10)
    ttk.Label(f, text=name).pack(anchor="w")
    v = tk.DoubleVar(value=val)
    tk.Scale(f, from_=lo, to=hi, resolution=res, orient="horizontal", length=220, variable=v,
             command=lambda *_: redraw()).pack()
    V[name] = v
result = {}


def redraw():
    base, mx, step, fac = (V[k].get() for k in ("BASE s", "MAX s", "STEP s", "FACTOR"))
    fixed = simulate(base, mx, step, fac, adaptive=False)
    adapt = simulate(base, mx, step, fac, adaptive=True)
    result.update(fixed=fixed, adapt=adapt)
    cv.delete("all")
    w, h = cv.winfo_width() or 1150, cv.winfo_height() or 380
    total = len(audio) / SR + mx + 0.3
    X = lambda t: 10 + t / total * (w - 20)
    for t in range(int(total) + 1):
        cv.create_line(X(t), 20, X(t), h - 10, fill="#f1f3f5")
        cv.create_text(X(t), 10, text=f"{t}s", fill="#868e96")
    # Wellenform
    step_px = max(1, len(audio) // int(w))
    env = np.abs(audio[: len(audio) // step_px * step_px]).reshape(-1, step_px).max(axis=1)
    for i, a in enumerate(env):
        t = i * step_px / SR
        cv.create_line(X(t), 90 - a * 60, X(t), 90 + a * 60, fill="#adb5bd")
    for a, b in pauses:
        cv.create_text((X(a) + X(b)) / 2, 165, text=f"{b - a:.2f}", fill="#495057", font=("TkDefaultFont", 9))
    cv.create_text(12, 165, anchor="w", text="Pausen (gemessen):", fill="#495057", font=("TkDefaultFont", 9))

    def lane(y, label, res, color):
        cuts, hist, ready = res
        cv.create_text(12, y - 28, anchor="w", text=label, font=("TkDefaultFont", 10, "bold"), fill=color)
        # Schwellenverlauf als Treppe
        pts = []
        for (t0, thr), (t1, _) in zip(hist, hist[1:]):
            pts += [X(t0), y - thr * 20, X(t1), y - thr * 20]
        if len(pts) >= 4:
            cv.create_line(*pts, fill=color, width=2)
        for t, thr in cuts:
            cv.create_line(X(t), y - 50, X(t), y + 12, fill="#e03131", width=3)
            cv.create_text(X(t), y + 22, text="Schnitt", fill="#e03131", font=("TkDefaultFont", 9))
        cv.create_line(X(ready), y - 50, X(ready), y + 12, fill="#2f9e44", width=3, dash=(5, 3))
        cv.create_text(X(ready), y + 22, text="Satzende erkannt", fill="#2f9e44", font=("TkDefaultFont", 9))

    lane(250, f"fest {base * 1000:.0f} ms", fixed, "#1971c2")
    lane(340, "adaptiv", adapt, "#e8590c")

    info.delete("1.0", "end")
    end = fine[-1]["end"] / SR if fine else 0
    info.insert("end", f"Gemessene Pausen: {', '.join(f'{b - a:.2f}' for a, b in pauses)} s"
                + (f"   (Sollpausen der Testaufnahme: {', '.join(map(str, soll))} s)" if soll else "") + "\n")
    info.insert("end", f"Fest:    {len(fixed[0]) + 1} Äußerung(en) – {len(fixed[0])}× mitten im Satz geschnitten; "
                       f"Reaktion {fixed[2] - end:.2f} s nach dem letzten Wort\n")
    info.insert("end", f"Adaptiv: {len(adapt[0]) + 1} Äußerung(en) – {len(adapt[0])}× geschnitten; "
                       f"Reaktion {adapt[2] - end:.2f} s nach dem letzten Wort (Preis der Geduld)\n")
    info.insert("end", "Linien = Schwelle im Zeitverlauf (höher = wartet länger). Rot = Schnitt, grün = Satzende.\n"
                       "Für den Sprechtrainer: lieber zu lange warten als unterbrechen.")


cv.bind("<Configure>", lambda e: redraw())
root.after(100, redraw)
if "--smoke" in sys.argv:
    root.withdraw()
    root.after(1500, lambda: (print(f"smoke ok: fest {len(result['fixed'][0])} Schnitte, "
                                    f"adaptiv {len(result['adapt'][0])} Schnitte, Pausen "
                                    f"{[round(b - a, 2) for a, b in pauses]}"), root.destroy()))
root.mainloop()
