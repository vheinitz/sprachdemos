"""Telefonkanal-Simulation: Wie klingt (und wie erkennt Whisper) ein Anruf statt eines Headsets?

Der Prototyp termin wurde mit einem Headset getestet – am Telefon kommt aber ganz anderes
Audio an: Band 300–3400 Hz (ITU-T G.712), 8 kHz, ein verlustbehafteter Sprachcodec,
verlorene RTP-Pakete und Hintergrundrauschen. Diese Demo schickt eine Aufnahme durch genau
diese Kette (_telefon.py, Codecs echt über FFmpeg/PyAV) und zeigt:
  * Spektrogramm vorher/nachher – oberhalb 3,4 kHz ist alles weg (Zischlaute s/f/sch!)
  * beide Fassungen zum Anhören
  * Whisper-Transkript beider Fassungen, WER gegenüber dem Original-Transkript, avg_logprob
Fachbegriffe: Kanalsimulation (channel simulation), narrowband/wideband, Codec, packet loss
concealment (PLC), SNR. Referenzwerkzeug der ITU: G.191 Software Tool Library (STL).
"""
META = {
    "title": "Telefonkanal: Codec, Band, Paketverlust, Rauschen",
    "group": 8, "order": 2,
    "summary": "Simuliert die Telefonstrecke: G.712-Band 300–3400 Hz, 8 kHz, echte Sprachcodecs (G.711 μ/A-law, "
               "G.726, G.723.1, AMR-NB 12,2/4,75, Opus, Speex; G.722 HD Voice als Gegenbeispiel), "
               "Paketverlust in 20-ms-Rahmen mit/ohne PLC und Rauschen mit Ziel-SNR. Spektrogramm vorher/nachher, "
               "beide Fassungen anhören, Whisper-Transkript mit WER. Gemessen: bei AMR-NB 4,75 kbit/s oder "
               "20 dB SNR wird aus „Dezember“ „September“.",
    "technik": ["Kanalsimulation", "ITU-T G.712", "narrowband 8 kHz", "G.711", "AMR-NB", "Opus", "G.722 wideband",
                "packet loss", "PLC", "SNR", "WER"],
    "links": [("ITU-T G.711 (PCM, μ-law/A-law)", "https://www.itu.int/rec/T-REC-G.711"),
              ("ITU-T G.712 (Übertragungseigenschaften, Telefonband)", "https://www.itu.int/rec/T-REC-G.712"),
              ("ITU-T G.191 Software Tool Library", "https://www.itu.int/rec/T-REC-G.191"),
              ("Opus Codec", "https://opus-codec.org/"),
              ("PyAV", "https://pyav.org/")],
    "search": ["3GPP AMR-NB TS 26.090", "packet loss concealment VoIP", "telephone speech recognition 8 kHz upsampling"],
    "requires": ["faster_whisper", "av", "scipy"],
    "mic": True, "gui": True,
}

import sys
import threading
import tkinter as tk
from tkinter import ttk

import numpy as np

import _telefon as T
import common

if "--mic" in sys.argv:
    SOURCES = {"Mikrofon (4 s)": common.record(4.0)}
else:
    SOURCES = {f"{k}: {common.sample_text(k)}": common.read_wav(common.sample(k))
               for k in ("termin", "stockend", "absagen", "labor")}

root = tk.Tk()
root.title("Telefonkanal-Simulation")
root.geometry("1200x780")
ttk.Style().theme_use("clam")

ctl = ttk.Frame(root, padding=8)
ctl.pack(fill="x")
v_src = tk.StringVar(value=next(iter(SOURCES)))
v_codec = tk.StringVar(value="G.711 A-law 64 kbit/s")
v_band = tk.BooleanVar(value=True)
v_loss = tk.DoubleVar(value=0)
v_plc = tk.BooleanVar(value=True)
v_snr = tk.DoubleVar(value=40)          # 40 dB gilt hier als „kein Rauschen“ (Regler ganz rechts)

row1 = ttk.Frame(ctl)
row1.pack(fill="x")
ttk.Label(row1, text="Aufnahme").pack(side="left")
ttk.Combobox(row1, textvariable=v_src, values=list(SOURCES), width=70, state="readonly").pack(side="left", padx=6)
ttk.Label(row1, text="Codec").pack(side="left", padx=(12, 0))
ttk.Combobox(row1, textvariable=v_codec, values=list(T.CODECS), width=28, state="readonly").pack(side="left", padx=6)
row2 = ttk.Frame(ctl)
row2.pack(fill="x", pady=4)
ttk.Checkbutton(row2, text="Telefonband 300–3400 Hz", variable=v_band).pack(side="left")
ttk.Label(row2, text="   Paketverlust %").pack(side="left")
tk.Scale(row2, from_=0, to=40, resolution=1, orient="horizontal", length=180, variable=v_loss).pack(side="left")
ttk.Checkbutton(row2, text="PLC (letztes Paket wiederholen)", variable=v_plc).pack(side="left", padx=6)
ttk.Label(row2, text="   SNR dB (40 = aus)").pack(side="left")
tk.Scale(row2, from_=0, to=40, resolution=1, orient="horizontal", length=180, variable=v_snr).pack(side="left")
row3 = ttk.Frame(ctl)
row3.pack(fill="x")
ttk.Button(row3, text="Original anhören", command=lambda: threading.Thread(
    target=common.play, args=(SOURCES[v_src.get()],), daemon=True).start()).pack(side="left")
ttk.Button(row3, text="Telefon anhören", command=lambda: threading.Thread(
    target=lambda: common.play(simulate()[0]), daemon=True).start()).pack(side="left", padx=6)
ttk.Button(row3, text="Transkribieren (Whisper small)", command=lambda: threading.Thread(
    target=run_asr, daemon=True).start()).pack(side="left", padx=6)
lbl_codec = ttk.Label(row3, foreground="#555")
lbl_codec.pack(side="left", padx=12)

cv = tk.Canvas(root, bg="white", height=420)
cv.pack(fill="both", expand=True, padx=8)
out = tk.Text(root, height=8, font=("DejaVu Sans Mono", 10), wrap="word")
out.pack(fill="x", padx=8, pady=8)


def kanal() -> T.Kanal:
    snr = v_snr.get()
    return T.Kanal(codec=v_codec.get(), band=v_band.get(), verlust=v_loss.get() / 100, plc=v_plc.get(),
                   snr_db=None if snr >= 40 else snr)


def simulate():
    return T.simulate(SOURCES[v_src.get()], kanal())


def spectrogram(x: np.ndarray, n=512, hop=160) -> np.ndarray:
    """Betragsspektrum in dB (Hann-Fenster); Zeilen = Frequenz 0..8 kHz."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, n)), n)[::hop] * np.hanning(n)
    s = 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)).T + 1e-6)
    return np.clip((s - (s.max() - 70)) / 70, 0, 1)        # 70 dB Dynamik


_images = []                               # Referenzen halten, sonst räumt Python die Bilder weg


def draw_spec(spec: np.ndarray, y0: int, h: int, w: int, title: str):
    # Als PhotoImage zeichnen: ein put() mit allen Pixeln ist um Größenordnungen schneller
    # als tausende Canvas-Rechtecke
    fbins, tbins = spec.shape
    ti = np.linspace(0, tbins - 1, w).astype(int)
    fi = np.linspace(fbins - 1, 0, h).astype(int)            # oben = hohe Frequenz
    g = (255 - spec[np.ix_(fi, ti)] * 255).astype(int)
    rows = ("{" + " ".join(f"#{v:02x}{v:02x}{v:02x}" for v in row) + "}" for row in g)
    img = tk.PhotoImage(width=w, height=h)
    img.put(" ".join(rows))
    _images.append(img)
    cv.create_image(40, y0, anchor="nw", image=img)
    for khz in (1, 2, 3, 4, 6, 8):
        yy = y0 + h - khz / 8 * h
        cv.create_text(20, yy, text=f"{khz}k", fill="#868e96", font=("TkDefaultFont", 8))
    cv.create_text(48, y0 + 10, anchor="w", text=title, fill="#c92a2a", font=("TkDefaultFont", 10, "bold"))


def redraw(*_):
    cv.delete("all")
    _images.clear()
    w, h = max(cv.winfo_width(), 600) - 50, max(cv.winfo_height(), 300)
    x = SOURCES[v_src.get()]
    y, info = simulate()
    draw_spec(spectrogram(x), 0, h // 2 - 4, w, "Original (16 kHz)")
    draw_spec(spectrogram(y), h // 2 + 4, h // 2 - 4, w, f"Telefon: {v_codec.get()}")
    for yy in (h // 2 + 4 + (h // 2 - 4) * (1 - 3.4 / 8),):
        cv.create_line(40, yy, w + 40, yy, fill="#e8590c", dash=(4, 3))
        cv.create_text(w + 30, yy - 8, anchor="e", text="3,4 kHz", fill="#e8590c")
    lbl_codec.configure(text=f"{T.CODECS[v_codec.get()][3]} · verlorene Pakete: {info['pakete_verloren']}")
    return y


def run_asr():
    x = SOURCES[v_src.get()]
    y, info = simulate()
    ref, s1, _ = common.transcribe(x)
    hyp, s2, _ = common.transcribe(y)
    lp = lambda segs: np.mean([s.avg_logprob for s in segs]) if segs else float("nan")
    msg = (f"Original : {ref}\n           avg_logprob {lp(s1):.2f}\n"
           f"Telefon  : {hyp}\n           avg_logprob {lp(s2):.2f}   WER gegenüber Original-Transkript: "
           f"{T.wer(ref, hyp):.0%}   ({v_codec.get()}, Verlust {v_loss.get():.0f} %, "
           f"SNR {'aus' if v_snr.get() >= 40 else f'{v_snr.get():.0f} dB'})\n")
    root.after(0, lambda: (out.insert("end", msg + "\n"), out.see("end")))
    return ref, hyp


_pending = None


def schedule(*_):
    """Debounce: beim Ziehen eines Reglers erst neu rechnen, wenn er 200 ms ruht."""
    global _pending
    if _pending:
        root.after_cancel(_pending)
    _pending = root.after(200, redraw)


for v in (v_src, v_codec, v_band, v_loss, v_plc, v_snr):
    v.trace_add("write", schedule)
cv.bind("<Configure>", schedule)

if "--smoke" in sys.argv:                 # Selbsttest ohne sichtbares Fenster
    root.withdraw()

    def smoke():
        v_codec.set("AMR-NB 4,75 kbit/s")
        redraw()
        ref, hyp = run_asr()
        print(f"smoke ok: Original „{ref}“ → AMR-NB 4,75 „{hyp}“", flush=True)
        root.destroy()
    root.after(300, smoke)
root.mainloop()
