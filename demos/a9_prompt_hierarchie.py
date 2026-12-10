"""Prompt-Hierarchie (least-to-most prompting) als endlicher Automat.

Kern des Sprechtrainers: Die App wartet ohne Limit und unterbricht nie. Kommt lange keine
Antwort, gibt sie gestufte Hilfen – von der schwächsten zur stärksten (least-to-most):
  HINWEIS_1  Frage freundlich wiederholen
  HINWEIS_2  Anlauthilfe (phonematische Hilfe: „Es fängt mit O an.“)
  HINWEIS_3  Auswahlfrage / forced choice mit zwei „Bildern“ („Oma oder Opa?“)
  MODELL     App sagt die Antwort vor und lädt zum Nachsprechen ein
Sobald das Kind zu sprechen beginnt (VAD-Sprachbeginn), läuft keine Hilfe mehr an.
Die Zeitschwellen sind hier für die Demo kurz; im Plan stehen 8 / 15 / 25 s als Startwerte,
festzulegen mit der Logopädie. Die erreichte Hinweisstufe ist die zweite Fortschrittszahl
neben der Antwortlatenz.
"""
META = {
    "title": "Prompt-Hierarchie (Hinweisstufen)",
    "group": 9, "order": 1,
    "summary": "FSM Frage → Warten (ohne Limit) → Hinweis 1 (Wiederholen) → Hinweis 2 (Anlauthilfe) → "
               "Hinweis 3 (Auswahl aus zwei Bildern, anklickbar) → Modell (vorsprechen). Zeitschwellen per "
               "Regler, Antwort per Texteingabe, Klick auf ein Bild oder Mikrofon (Häkchen). Piper spricht "
               "Frage und Hinweise; sobald gesprochen wird, startet kein Hinweis mehr.",
    "technik": ["Prompting", "Prompt-Hierarchie", "least-to-most", "Anlauthilfe", "forced choice",
                "time delay", "FSM"],
    "links": [("Piper", "https://github.com/rhasspy/piper")],
    "search": ["least-to-most prompting hierarchy", "time delay prompting speech therapy", "Anlauthilfe Logopädie"],
    "requires": ["faster_whisper", "sounddevice"],
    "mic": True, "gui": True,
}

import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import common
import _listener
import _trainer

STATES = ["FRAGE", "WARTEN", "HINWEIS_1", "HINWEIS_2", "HINWEIS_3", "MODELL", "BEWERTEN", "LOB"]
LABEL = {"FRAGE": "Frage", "WARTEN": "Warten", "HINWEIS_1": "Hinweis 1\nwiederholen",
         "HINWEIS_2": "Hinweis 2\nAnlaut", "HINWEIS_3": "Hinweis 3\nAuswahl", "MODELL": "Modell\nvorsprechen",
         "BEWERTEN": "Bewerten", "LOB": "Lob /\nweiter"}
# Erlaubte Übergänge; jeder Wartezustand kann direkt zur Bewertung (Antwort kommt jederzeit)
EDGES = {("FRAGE", "WARTEN"), ("WARTEN", "HINWEIS_1"), ("HINWEIS_1", "HINWEIS_2"), ("HINWEIS_2", "HINWEIS_3"),
         ("HINWEIS_3", "MODELL"), ("BEWERTEN", "LOB"), ("LOB", "FRAGE")}
EDGES |= {(s, "BEWERTEN") for s in ("WARTEN", "HINWEIS_1", "HINWEIS_2", "HINWEIS_3", "MODELL")}
WAITING = ("WARTEN", "HINWEIS_1", "HINWEIS_2", "HINWEIS_3", "MODELL")

SMOKE = "--smoke" in sys.argv
catalog = [q for q in _trainer.load_catalog() if q["stufe"] <= 2]


class Trainer:
    def __init__(self, root):
        self.root = root
        root.title("Prompt-Hierarchie – Sprechtrainer")
        self.state = None
        self.idx = 0
        self.t_wait = 0.0                      # Start des Wartens (Frageende)
        self.t_level = 0.0                     # Zeitpunkt der letzten Hilfe
        self.speaking = False                  # TTS läuft → Timer anhalten, Mikro taub
        self.stop_ev = threading.Event()
        self.listener = _listener.Listener(pause_s=1.5, on_onset=self.on_onset)
        self.log = []

        self.cv = tk.Canvas(root, width=980, height=330, bg="white")
        self.cv.pack(fill="both", expand=True)
        self.cv.tag_bind("pic", "<Button-1>", self.on_pic)
        ctl = ttk.Frame(root, padding=6)
        ctl.pack(fill="x")
        self.thr = []
        for i, (name, val) in enumerate((("Hinweis 1 nach s", 4), ("Hinweis 2 nach weiteren s", 4),
                                         ("Hinweis 3 nach weiteren s", 4), ("Modell nach weiteren s", 5))):
            f = ttk.Frame(ctl)
            f.pack(side="left", padx=6)
            ttk.Label(f, text=name).pack(anchor="w")
            v = tk.DoubleVar(value=val)
            tk.Scale(f, from_=1, to=30, orient="horizontal", length=170, variable=v).pack()
            self.thr.append(v)
        row = ttk.Frame(root, padding=6)
        row.pack(fill="x")
        ttk.Label(row, text="Antwort tippen:").pack(side="left")
        self.entry = ttk.Entry(row, width=30)
        self.entry.pack(side="left", padx=4)
        self.entry.bind("<Return>", lambda e: self.answer(self.entry.get(), "Text"))
        ttk.Button(row, text="Senden", command=lambda: self.answer(self.entry.get(), "Text")).pack(side="left")
        self.tts_on = tk.BooleanVar(value=not SMOKE)
        ttk.Checkbutton(row, text="Piper spricht", variable=self.tts_on).pack(side="left", padx=12)
        self.mic_on = tk.BooleanVar(value="--mic" in sys.argv)
        ttk.Checkbutton(row, text="Mikrofon", variable=self.mic_on).pack(side="left")
        ttk.Button(row, text="Nächste Frage", command=self.next_question).pack(side="left", padx=12)
        self.status = ttk.Label(root, padding=6, font=("TkDefaultFont", 11))
        self.status.pack(fill="x")

        self.go("FRAGE")
        self.tick()

    # ---------------------------------------------------------------- FSM
    def go(self, new):
        assert self.state is None or (self.state, new) in EDGES, f"Übergang {self.state} → {new} nicht erlaubt"
        self.state = new
        q = catalog[self.idx]
        if new == "FRAGE":
            self.entry.delete(0, "end")
            self.say(q["frage"], then=lambda: self.go("WARTEN"))
        elif new == "WARTEN":
            self.t_wait = self.t_level = time.time()
            self.listener.speech_started = False
            self.start_mic()
        elif new == "HINWEIS_1":
            self.hint("Ich frage nochmal: " + q["frage"])
        elif new == "HINWEIS_2":
            self.hint(q["anlaut"])
        elif new == "HINWEIS_3":
            a, b = q["auswahl"]
            self.hint(f"{a} oder {b}?")
        elif new == "MODELL":
            self.hint(q["modell"])
        self.draw()

    def hint(self, text):
        self.t_level = time.time()
        self.stop_mic()                         # sonst hört das Mikrofon den Lautsprecher
        self.say(text, then=self.start_mic)

    def tick(self):
        """Zeitgesteuerte Übergänge – nur, solange das Kind noch nicht spricht."""
        if self.state in WAITING[:-1] and not self.speaking and not self.listener.speech_started:
            level = WAITING.index(self.state)
            if time.time() - self.t_level >= self.thr[level].get():
                self.go(WAITING[level + 1])
        self.draw_timer()
        self.root.after(100, self.tick)

    def answer(self, text, source):
        if self.state not in WAITING or not text.strip():
            return
        level = WAITING.index(self.state)
        latency = time.time() - self.t_wait
        self.stop_mic()
        self.go("BEWERTEN")
        q = catalog[self.idx]
        ev = _trainer.evaluate(q, text)
        fb = _trainer.feedback(q, ev)
        self.log.append({"frage": q["id"], "hinweis_stufe": level, "latenz_s": round(latency, 1),
                         "antwort": text, "quelle": source, "ok": ev["ok"]})
        self.status.configure(text=f"Antwort „{text}“ ({source}) nach {latency:.1f} s, Hinweisstufe {level} · "
                                   f"Treffer {ev['match'] or '-'} ({ev['score']:.2f}) → {fb}")
        self.go("LOB")
        self.say(fb, then=lambda: self.root.after(1500, self.next_question))

    def next_question(self):
        if self.state in WAITING or self.state == "BEWERTEN":
            return
        self.idx = (self.idx + 1) % len(catalog)
        self.go("FRAGE")

    def on_pic(self, _e):
        cur = self.cv.find_withtag("current")
        tags = self.cv.gettags(cur[0]) if cur else ()
        word = next((t[4:] for t in tags if t.startswith("pic:")), None)
        if word:
            self.answer(word, "Bild")

    # ---------------------------------------------------------------- Audio
    def say(self, text, then=None):
        self.speaking = True
        self.status.configure(text=f"App: {text}")

        def run():
            if self.tts_on.get():
                common.speak(text)
                time.sleep(0.25)
            else:
                time.sleep(0.4)
            self.root.after(0, done)

        def done():
            self.speaking = False
            if then:
                then()
        threading.Thread(target=run, daemon=True).start()

    def on_onset(self, _lat):
        self.root.after(0, self.draw)

    def start_mic(self):
        if not self.mic_on.get() or self.state not in WAITING:
            return
        self.stop_ev = threading.Event()
        ev = self.stop_ev

        def run():
            u = self.listener.listen(stop=ev)
            if u is None or ev.is_set():
                return
            q = catalog[self.idx]
            text, _, _ = common.transcribe(u.audio, initial_prompt=_trainer.whisper_prompt(q))
            self.root.after(0, lambda: self.answer(text or "(unverständlich)", "Mikrofon"))
        threading.Thread(target=run, daemon=True).start()

    def stop_mic(self):
        self.stop_ev.set()

    # ---------------------------------------------------------------- Zeichnen
    def draw(self):
        cv = self.cv
        cv.delete("fsm", "pic")
        w = cv.winfo_width() or 980
        order = ["FRAGE", "WARTEN", "HINWEIS_1", "HINWEIS_2", "HINWEIS_3", "MODELL", "BEWERTEN", "LOB"]
        bw = (w - 40) / len(order)
        for i, s in enumerate(order):
            x0 = 20 + i * bw
            fill = "#2b6cb0" if s == self.state else "#e9ecef"
            cv.create_rectangle(x0 + 4, 20, x0 + bw - 4, 70, fill=fill, outline="#adb5bd", tags="fsm")
            cv.create_text(x0 + bw / 2, 45, text=LABEL[s], fill="white" if s == self.state else "#343a40",
                           justify="center", tags="fsm")
            if i:
                cv.create_line(x0 - 4, 45, x0 + 4, 45, arrow="last", tags="fsm")
        q = catalog[self.idx]
        cv.create_text(20, 100, anchor="w", text=f"Stufe {q['stufe']}: {q['frage']}",
                       font=("TkDefaultFont", 16, "bold"), tags="fsm")
        if self.listener.speech_started and self.state in WAITING:
            cv.create_text(20, 130, anchor="w", text="Kind spricht – keine weiteren Hinweise",
                           fill="#2f9e44", font=("TkDefaultFont", 11, "bold"), tags="fsm")
        if self.state in ("HINWEIS_3", "MODELL"):          # zwei „Bilder“ zum Anklicken
            colors = ["#ffd43b", "#74c0fc"]
            for i, word in enumerate(q["auswahl"]):
                x = w / 2 - 170 + i * 220
                tag = ("pic", f"pic:{word}")
                cv.create_rectangle(x, 160, x + 140, 300, fill=colors[i], outline="#495057", width=2, tags=tag)
                cv.create_oval(x + 40, 180, x + 100, 240, fill="white", outline="#495057", tags=tag)
                cv.create_text(x + 70, 270, text=word, font=("TkDefaultFont", 14, "bold"), tags=tag)

    def draw_timer(self):
        self.cv.delete("timer")
        if self.state in WAITING:
            t = time.time() - self.t_wait
            nxt = ""
            lvl = WAITING.index(self.state)
            if lvl < 4 and not self.listener.speech_started:
                nxt = f" · nächste Hilfe in {max(0, self.thr[lvl].get() - (time.time() - self.t_level)):.0f} s"
            self.cv.create_text((self.cv.winfo_width() or 980) - 20, 100, anchor="e",
                                text=f"wartet seit {t:.0f} s{nxt}", fill="#868e96", tags="timer",
                                font=("TkDefaultFont", 11))


root = tk.Tk()
app = Trainer(root)
root.bind("<Configure>", lambda e: app.draw() if e.widget is root else None)
if SMOKE:
    root.withdraw()
    for v in app.thr:
        v.set(1)

    def check():
        seen = app.state
        root.after(500, lambda: app.answer("Uma", "Text") if app.state in WAITING else None)
        root.after(1200, lambda: (print(f"smoke ok: erreicht {seen}, Protokoll {app.log}"), root.destroy()))
    root.after(4200, check)
root.mainloop()
