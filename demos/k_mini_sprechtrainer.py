"""Mini-Sprechtrainer: die ganze Kette der Sprechtrainer-App in einem kleinen Prototyp.

Piper fragt → Listener wartet ohne Limit (Endpointing 1,5 s) → Whisper (mit erwarteten
Wörtern im initial_prompt) → Bewertung (Stufe 1–2: erwartetes Wort, unscharf; Stufe 3–4:
Wortzahl) → Lob oder freundliches Danke, nie „falsch“ → nächste Frage.
Kommt lange nichts, folgen gestufte Hilfen (Anlaut, Auswahl, Vorsprechen) wie in der Demo
„Prompt-Hierarchie“. Jede Frage wird als Zeile in data/sitzungen/<Datum>.jsonl
protokolliert (Antwortlatenz, Hinweisstufe, Wortzahl, Sprechtempo, Konfidenz, Text) – das
ist die Datengrundlage für den Fortschritt über Wochen.

Ohne Mikrofon: Antwort ins Textfeld tippen (Latenz = Tippbeginn ist dann nicht sinnvoll,
gemessen wird bis zum Absenden). Fragenkatalog: data/fragen.json (wird angelegt, editierbar).
"""
META = {
    "title": "Mini-Sprechtrainer (ganze Kette)",
    "group": "K", "order": 1,
    "summary": "Kleiner Prototyp der Sprechtrainer-App: Avatar fragt per Piper, wartet ohne Zeitlimit, "
               "gibt nach langer Stille gestufte Hilfen, erkennt mit Whisper (erwartete Wörter im Prompt), "
               "bewertet tolerant (Oma ≈ Uma), lobt und protokolliert Latenz, Hinweisstufe, Wortzahl und "
               "Sprechtempo als JSONL pro Sitzung. Ohne Mikrofon per Texteingabe.",
    "combines": ["Piper TTS", "Silero-VAD (Endpointing 1,5 s)", "faster-whisper + initial_prompt",
                 "FSM mit Prompt-Hierarchie", "unscharfer Wortabgleich", "Antwortlatenz-Log"],
    "technik": ["Sprechtrainer", "Prompt-Hierarchie", "Antwortlatenz", "JSONL", "Avatar"],
    "links": [("faster-whisper", "https://github.com/SYSTRAN/faster-whisper"),
              ("Piper", "https://github.com/rhasspy/piper"),
              ("Silero VAD", "https://github.com/snakers4/silero-vad")],
    "requires": ["faster_whisper", "sounddevice"],
    "mic": True, "gui": True,
}

import datetime as dt
import json
import math
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import common
import _listener
import _trainer

SMOKE = "--smoke" in sys.argv
USE_MIC = "--mic" in sys.argv
HINT_AFTER = [8.0, 15.0, 25.0, 35.0]     # s seit Frageende bis Hinweis 1/2/3/Modell (Plan: 8/15/25)
if SMOKE:
    HINT_AFTER = [0.5, 1.0, 1.5, 2.0]

SESSION_DIR = common.DATA / "sitzungen"
SESSION_DIR.mkdir(exist_ok=True)
LOG = SESSION_DIR / f"{dt.date.today().isoformat()}.jsonl"


class App:
    def __init__(self, root):
        self.root = root
        root.title("Mini-Sprechtrainer")
        self.catalog = _trainer.load_catalog()
        self.idx = -1
        self.mode = "idle"            # idle | speaking | waiting | thinking
        self.level = 0                # erreichte Hinweisstufe der aktuellen Frage
        self.t_wait = 0.0
        self.stars = 0
        self.stop_ev = threading.Event()
        self.listener = _listener.Listener(pause_s=1.5, on_onset=lambda l: setattr(self, "onset", l))
        self.onset = None
        self.mouth = 0.0
        self.results = []

        self.cv = tk.Canvas(root, width=760, height=420, bg="#fff9db")
        self.cv.pack(fill="both", expand=True)
        row = ttk.Frame(root, padding=8)
        row.pack(fill="x")
        ttk.Label(row, text="Antwort:").pack(side="left")
        self.entry = ttk.Entry(row, width=30, font=("TkDefaultFont", 14))
        self.entry.pack(side="left", padx=6)
        self.entry.bind("<Return>", lambda e: self.on_text())
        ttk.Button(row, text="Sagen", command=self.on_text).pack(side="left")
        ttk.Button(row, text="Start / nächste Frage", command=self.next_question).pack(side="left", padx=10)
        self.info = ttk.Label(root, padding=6, foreground="#666")
        self.info.pack(fill="x")
        self.text = ""
        self.animate()

    # ------------------------------------------------------------ Ablauf
    def next_question(self):
        if self.mode in ("speaking", "thinking"):
            return
        self.stop_ev.set()
        self.idx = (self.idx + 1) % len(self.catalog)
        self.level = 0
        self.onset = None
        q = self.catalog[self.idx]
        self.say(q["frage"], self.start_wait)

    def start_wait(self):
        self.mode = "waiting"
        self.t_wait = time.time()
        self.listener.speech_started = False
        self.listen()
        self.root.after(200, self.check_hints)

    def check_hints(self):
        if self.mode != "waiting":
            return
        if not self.listener.speech_started and self.level < 4 and \
                time.time() - self.t_wait >= HINT_AFTER[self.level]:
            q = self.catalog[self.idx]
            self.level += 1
            hint = {1: "Ich frage nochmal: " + q["frage"], 2: q["anlaut"],
                    3: f"{q['auswahl'][0]} oder {q['auswahl'][1]}?", 4: q["modell"]}[self.level]
            self.stop_ev.set()                       # Mikro taub, solange die App spricht
            self.say(hint, self.resume_wait)
            return
        self.root.after(200, self.check_hints)

    def resume_wait(self):
        self.mode = "waiting"
        self.listen()
        self.root.after(200, self.check_hints)

    def listen(self):
        if not USE_MIC:
            return
        self.stop_ev = threading.Event()
        ev = self.stop_ev
        q = self.catalog[self.idx]

        def run():
            u = self.listener.listen(stop=ev)
            if u is None or ev.is_set():
                return
            self.mode = "thinking"
            text, segs, _ = common.transcribe(u.audio, initial_prompt=_trainer.whisper_prompt(q))
            conf = round(sum(s.avg_logprob for s in segs) / len(segs), 2) if segs else None
            rate = round(len(text.split()) / u.speech_s, 2) if u.speech_s else None
            # Latenz relativ zum Frageende: Listener zählt ab seinem (Neu-)Start
            lat = (time.time() - self.t_wait) - (u.duration_s + self.listener.pause_s)
            self.root.after(0, lambda: self.finish(text or "", "Mikrofon", max(0.0, lat), conf, rate))
        threading.Thread(target=run, daemon=True).start()

    def on_text(self):
        txt = self.entry.get().strip()
        if self.mode == "waiting" and txt:
            self.entry.delete(0, "end")
            self.stop_ev.set()
            self.finish(txt, "Text", time.time() - self.t_wait, None, None)

    def finish(self, text, source, latency, conf, rate):
        q = self.catalog[self.idx]
        ev = _trainer.evaluate(q, text)
        fb = _trainer.feedback(q, ev)
        if ev["ok"]:
            self.stars += 1
        rec = {"zeit": dt.datetime.now().isoformat(timespec="seconds"), "frage": q["id"], "stufe": q["stufe"],
               "latenz_s": round(latency, 2), "hinweis_stufe": self.level, "woerter": ev["woerter"],
               "tempo_wps": rate, "konfidenz": conf, "text": text, "treffer": ev["match"], "ok": ev["ok"],
               "quelle": source}
        self.results.append(rec)
        if not SMOKE:
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.info.configure(text=f"„{text}“ · Latenz {latency:.1f} s · Hinweisstufe {self.level} · "
                                 f"{ev['woerter']} Wörter · Protokoll: {LOG.name}")
        self.say(fb, lambda: self.root.after(1200, self.next_question))

    # ------------------------------------------------------------ Ausgabe
    def say(self, text, then):
        self.mode = "speaking"
        self.text = text

        def run():
            if not SMOKE:
                common.speak(text)
                time.sleep(0.25)
            else:
                time.sleep(0.2)
            self.root.after(0, lambda: (setattr(self, "mode", "idle"), then()))
        threading.Thread(target=run, daemon=True).start()

    def animate(self):
        cv = self.cv
        cv.delete("all")
        w = cv.winfo_width() or 760
        cx, cy, r = w / 2, 170, 95
        ring = {"speaking": "#2b6cb0", "waiting": "#2f9e44", "thinking": "#f08c00"}.get(self.mode, "#adb5bd")
        pulse = 4 + 3 * math.sin(time.time() * 4) if self.mode == "waiting" else 4
        cv.create_oval(cx - r - 12, cy - r - 12, cx + r + 12, cy + r + 12, outline=ring, width=pulse)
        cv.create_oval(cx - r, cy - r, cx + r, cy + r, fill="#ffe8cc", outline="#e8590c", width=2)
        blink = (time.time() % 4) < 0.15
        for dx in (-35, 35):
            if blink:
                cv.create_line(cx + dx - 10, cy - 25, cx + dx + 10, cy - 25, width=3)
            else:
                cv.create_oval(cx + dx - 9, cy - 34, cx + dx + 9, cy - 16, fill="#343a40")
        if self.mode == "speaking":                          # Mund bewegt sich beim Sprechen
            self.mouth = 6 + 10 * abs(math.sin(time.time() * 9))
        else:
            self.mouth = 3
        cv.create_arc(cx - 35, cy + 10 - self.mouth, cx + 35, cy + 40 + self.mouth, start=200, extent=140,
                      style="arc", width=4)
        cv.create_text(cx, 300, text=self.text, font=("TkDefaultFont", 18, "bold"), width=w - 40)
        state = {"waiting": "Ich warte – lass dir Zeit.", "thinking": "Ich höre zu …",
                 "speaking": "", "idle": "Drück auf Start."}[self.mode]
        if self.mode == "waiting":
            state += f"   ({time.time() - self.t_wait:.0f} s)" + ("   du sprichst" if self.listener.speech_started else "")
        cv.create_text(cx, 350, text=state, font=("TkDefaultFont", 12), fill="#495057")
        cv.create_text(20, 20, anchor="nw", text="Sterne: " + "*" * self.stars, font=("TkDefaultFont", 16, "bold"),
                       fill="#f08c00")
        if not USE_MIC:
            cv.create_text(w - 20, 20, anchor="ne", text="ohne Mikrofon: Antwort tippen", fill="#868e96")
        self.root.after(60, self.animate)


root = tk.Tk()
app = App(root)
if SMOKE:
    root.withdraw()

    def answer(txt):
        app.entry.insert(0, txt)
        app.on_text()
    root.after(300, app.next_question)
    root.after(2500, lambda: answer("Uma"))           # nach Hinweisen, unscharfer Treffer
    root.after(5500, lambda: answer("Hund"))
    root.after(7500, lambda: (print("smoke ok:", [(r["frage"], r["hinweis_stufe"], r["ok"]) for r in app.results]),
                              root.destroy()))
root.mainloop()
