#!/usr/bin/env python3
"""Lokaler KI-Telefonassistent für Terminvereinbarung – GUI.

    python app.py                 # Mikrofon + Whisper 'small' + Piper-Stimme Thorsten
    python app.py -M base         # schnellere Erkennung
    python app.py --no-mic        # nur Texteingabe (Feld unten), Sprachausgabe bleibt
    python app.py --no-tts        # ohne Sprachausgabe
    python app.py --voice de_DE-kerstin-low.onnx

Alles läuft lokal: Silero-VAD + faster-whisper (ASR) → Regex-Grammatik (NLU) →
endlicher Automat (Dialogmanager) → Piper (TTS). Termine: appointments.json (FHIR Appointment).
"""
import argparse
import math
import queue
import random
import threading
import time
import tkinter as tk
from tkinter import ttk

import nlu
from dialog import DRAWN_EDGES, STATES, DialogManager
from store import AppointmentStore

# ------------------------------------------------------------------ Farben/Layout
BG = "#f7f8fa"
INK = "#1f2933"
MUTED = "#7b8794"
ACCENT = "#2b6cb0"
PATH = "#e8590c"
VISITED = "#dce8f7"
STATE_COLORS = {"idle": "#9aa5b1", "listening": "#2f9e44", "thinking": "#f08c00", "speaking": ACCENT}
STATE_TEXT = {"idle": "bereit", "listening": "hört zu …", "thinking": "denkt nach …", "speaking": "spricht …"}

# Knotenpositionen als Bruchteil der Canvas-Größe
POS = {
    "GREETING": (0.50, 0.06), "GET_INTENT": (0.50, 0.19), "IDENTIFY": (0.50, 0.32),
    "BOOK_DATE": (0.12, 0.47), "RESCHED_OLD": (0.37, 0.47), "CANCEL_OLD": (0.62, 0.47),
    "LAB_RESULT": (0.86, 0.47),
    "BOOK_CONFIRM": (0.12, 0.64), "RESCHED_NEW": (0.37, 0.60), "RESCHED_CONFIRM": (0.37, 0.73),
    "CANCEL_CONFIRM": (0.62, 0.62),
    "ANYTHING_ELSE": (0.50, 0.88), "GOODBYE": (0.74, 0.88), "END": (0.92, 0.88),
}
# Umwege für lange Kanten, damit sie keine Knoten kreuzen (Bruchteile, ohne Endpunkte)
ROUTES = {
    ("ANYTHING_ELSE", "GET_INTENT"): [(0.02, 0.88), (0.02, 0.19)],
    ("GET_INTENT", "GOODBYE"): [(0.98, 0.19), (0.98, 0.78), (0.74, 0.78)],
}
NODE_W, NODE_H = 118, 42


def clip_to_box(cx, cy, w, h, tx, ty):
    """Schnittpunkt der Strecke Mitte→Ziel mit dem Rand der Box."""
    dx, dy = tx - cx, ty - cy
    if dx == dy == 0:
        return cx, cy
    s = min((w / 2) / abs(dx) if dx else math.inf, (h / 2) / abs(dy) if dy else math.inf)
    return cx + dx * s, cy + dy * s


# ------------------------------------------------------------------ Zustandsgraph
class GraphView(tk.Canvas):
    def __init__(self, master):
        super().__init__(master, bg="white", highlightthickness=1, highlightbackground="#d9dee4")
        self.current = None
        self.visited: set[str] = set()
        self.path: list[tuple[str, str]] = []
        self.bind("<Configure>", lambda e: self.redraw())

    def update_state(self, current, path, reset=False):
        if reset:
            self.visited = set()
        self.current = current
        self.path = path
        self.visited.update([current] + [a for a, _ in path])
        self.redraw()

    def _xy(self, fx, fy):
        return fx * self.winfo_width(), fy * self.winfo_height()

    def _edge(self, a, b, color, width, dash=None):
        ax, ay = self._xy(*POS[a])
        bx, by = self._xy(*POS[b])
        wa = 70 if a == "END" else NODE_W
        wb = 70 if b == "END" else NODE_W
        mids = [self._xy(*p) for p in ROUTES.get((a, b), [])]
        first = mids[0] if mids else (bx, by)
        last = mids[-1] if mids else (ax, ay)
        p0 = clip_to_box(ax, ay, wa, NODE_H, *first)
        p1 = clip_to_box(bx, by, wb, NODE_H, *last)
        # Hin- und Rückkante nebeneinander statt übereinander
        if (b, a) in DRAWN_EDGES and not mids:
            # Normale immer aus derselben Richtung (sortiertes Paar), Versatz je Richtung ±
            (sx, sy), (tx, ty) = sorted([(ax, ay), (bx, by)])
            nx, ny = ty - sy, sx - tx
            n = math.hypot(nx, ny) or 1
            off = 6 if (ax, ay) < (bx, by) else -6
            p0 = (p0[0] + nx / n * off, p0[1] + ny / n * off)
            p1 = (p1[0] + nx / n * off, p1[1] + ny / n * off)
        pts = [p0, *mids, p1]
        self.create_line(*[c for p in pts for c in p], fill=color, width=width, arrow=tk.LAST,
                         arrowshape=(9, 11, 4), dash=dash)

    def redraw(self):
        self.delete("all")
        if self.winfo_width() < 50:
            return
        for a, b in DRAWN_EDGES:
            self._edge(a, b, "#b6bec8", 1.4)
        for a, b in self.path:   # Kanten dieses Gesprächszugs hervorheben
            self._edge(a, b, PATH, 3.2, dash=None if (a, b) in DRAWN_EDGES else (6, 3))
        for s, label in STATES.items():
            x, y = self._xy(*POS[s])
            w = 70 if s == "END" else NODE_W
            cur = s == self.current
            fill = ACCENT if cur else (VISITED if s in self.visited else "#f4f5f7")
            outline = ACCENT if cur or s in self.visited else "#aab4bf"
            self.create_rectangle(x - w / 2, y - NODE_H / 2, x + w / 2, y + NODE_H / 2,
                                  fill=fill, outline=outline, width=2 if cur else 1)
            self.create_text(x, y, text=label, fill="white" if cur else INK,
                             font=("DejaVu Sans", 9, "bold" if cur else "normal"), justify="center")
        self.create_text(8, self.winfo_height() - 8, anchor="sw", fill=MUTED, font=("DejaVu Sans", 8),
                         text="Dialogzustand (endlicher Automat) · orange = letzter Schritt · "
                              "gestrichelt = Abkürzung")


# ------------------------------------------------------------------ Avatar
class Avatar(tk.Canvas):
    def __init__(self, master, level_fn):
        super().__init__(master, width=280, height=280, bg=BG, highlightthickness=0)
        self.level_fn = level_fn
        self.mode = "idle"
        self.blink_until = 0.0
        self.next_blink = time.time() + 3
        self.t0 = time.time()
        self._tick()

    def _tick(self):
        now = time.time()
        if now > self.next_blink:
            self.blink_until = now + 0.14
            self.next_blink = now + random.uniform(2.5, 5.5)
        self._draw(now)
        self.after(40, self._tick)

    def _draw(self, now):
        self.delete("all")
        cx, cy = 140, 135
        color = STATE_COLORS[self.mode]
        pulse = 4 * math.sin((now - self.t0) * 4) if self.mode in ("listening", "thinking") else 0
        r = 118 + pulse
        self.create_oval(cx - r, cy - r, cx + r, cy + r, outline=color, width=6)
        self.create_oval(cx - 100, cy - 100, cx + 100, cy + 100, fill="#dfe9f6", outline="#c3d3e8", width=2)
        # Augen (blinzeln; beim Nachdenken nach oben schauen)
        ey = cy - 25 - (8 if self.mode == "thinking" else 0)
        for ex in (cx - 35, cx + 35):
            if now < self.blink_until:
                self.create_line(ex - 13, ey, ex + 13, ey, width=4, fill=INK, capstyle=tk.ROUND)
            else:
                self.create_oval(ex - 12, ey - 15, ex + 12, ey + 15, fill="white", outline=INK, width=2)
                py = ey - 6 if self.mode == "thinking" else ey + 2
                self.create_oval(ex - 6, py - 6, ex + 6, py + 6, fill=INK, outline="")
        # Mund: folgt beim Sprechen der Lautstärke der Sprachausgabe
        my = cy + 42
        if self.mode == "speaking":
            h = 3 + 26 * self.level_fn()
            self.create_oval(cx - 30, my - h / 2, cx + 30, my + h / 2, fill="#8a2f3c", outline=INK, width=2)
        elif self.mode == "thinking":
            for i in range(3):
                on = int((now - self.t0) * 3) % 3 == i
                self.create_oval(cx - 26 + i * 22, my - 5, cx - 16 + i * 22, my + 5,
                                 fill=color if on else "#c3d3e8", outline="")
        else:
            self.create_arc(cx - 30, my - 22, cx + 30, my + 12, start=200, extent=140,
                            style=tk.ARC, width=3, outline=INK)
        # Headset-Bügel als Hinweis "Telefon"
        self.create_arc(cx - 108, cy - 112, cx + 108, cy + 60, start=10, extent=160, style=tk.ARC,
                        width=5, outline="#52606d")
        self.create_line(cx - 104, cy - 10, cx - 70, cy + 55, width=4, fill="#52606d", capstyle=tk.ROUND)
        self.create_oval(cx - 74, cy + 50, cx - 62, cy + 62, fill="#52606d", outline="")


# ------------------------------------------------------------------ Anwendung
class App:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.ui = queue.Queue()            # Worker-Threads → Tk-Thread
        self.events = queue.Queue()        # Tk/ASR → Dialog-Thread
        self.store = AppointmentStore(args.store) if args.store else AppointmentStore()
        self.store.listeners.append(lambda: self.ui.put(("appointments",)))
        self.dm = DialogManager(self.store)
        self.speaker = None
        self.listener = None
        self.in_call = False
        # Testmodus: Anruferäußerungen aus Datei statt Mikrofon
        self.feed = [l.strip() for l in open(args.feed, encoding="utf-8") if l.strip()] if args.feed else []
        self._build()
        self._refresh_appointments()
        threading.Thread(target=self._load_models, daemon=True).start()
        threading.Thread(target=self._dialog_loop, daemon=True).start()
        self.root.after(50, self._poll)

    # ---------------------------------------------------------------- Aufbau
    def _build(self):
        r = self.root
        r.title("Lokaler KI-Telefonassistent – Terminvereinbarung")
        r.configure(bg=BG)
        r.geometry("1280x820")
        r.protocol("WM_DELETE_WINDOW", self.quit)
        st = ttk.Style()
        st.theme_use("clam")
        st.configure("TFrame", background=BG)
        st.configure("TLabel", background=BG, foreground=INK, font=("DejaVu Sans", 10))
        st.configure("Head.TLabel", font=("DejaVu Sans", 13, "bold"))
        st.configure("Muted.TLabel", foreground=MUTED, font=("DejaVu Sans", 9))
        st.configure("Treeview", font=("DejaVu Sans", 9), rowheight=22)
        st.configure("Level.Horizontal.TProgressbar", troughcolor="#e4e7eb", background="#2f9e44")

        left = ttk.Frame(r, padding=12)
        left.pack(side=tk.LEFT, fill=tk.Y)
        right = ttk.Frame(r, padding=(0, 12, 12, 12))
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # links: Avatar, Status, Pegel, Termine
        ttk.Label(left, text="Lokaler KI-Assistent", style="Head.TLabel").pack()
        ttk.Label(left, text="offline · Whisper · Piper · Regex-Grammatik", style="Muted.TLabel").pack()
        self.avatar = Avatar(left, lambda: self.speaker.level() if self.speaker else 0.0)
        self.avatar.pack(pady=6)
        self.status = ttk.Label(left, text="Lade Modelle …", font=("DejaVu Sans", 11, "bold"))
        self.status.pack()
        lv = ttk.Frame(left)
        lv.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(lv, text="Mikrofon", style="Muted.TLabel").pack(side=tk.LEFT)
        self.level = ttk.Progressbar(lv, style="Level.Horizontal.TProgressbar", maximum=60, length=180)
        self.level.pack(side=tk.LEFT, padx=6)
        self.level_txt = ttk.Label(lv, text="", style="Muted.TLabel", width=8)
        self.level_txt.pack(side=tk.LEFT)
        self.partial = ttk.Label(left, text="", style="Muted.TLabel", wraplength=320, justify=tk.LEFT)
        self.partial.pack(fill=tk.X, pady=(4, 0))

        btns = ttk.Frame(left)
        btns.pack(fill=tk.X, pady=10)
        self.call_btn = ttk.Button(btns, text="Anruf starten", command=self.start_call, state=tk.DISABLED)
        self.call_btn.pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(btns, text="Auflegen", command=self.hang_up).pack(side=tk.LEFT, padx=(6, 0))

        ttk.Label(left, text="Termine (appointments.json)", style="Head.TLabel").pack(anchor=tk.W, pady=(8, 2))
        self.tree = ttk.Treeview(left, columns=("start", "patient", "status"), show="headings", height=9)
        for c, t, w in (("start", "Termin", 140), ("patient", "Patient", 115), ("status", "Status", 75)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor=tk.W)
        self.tree.tag_configure("cancelled", foreground=MUTED)
        self.tree.pack(fill=tk.BOTH, expand=True)

        # rechts: Graph oben, Gesprächsverlauf unten
        self.graph = GraphView(right)
        self.graph.pack(fill=tk.BOTH, expand=True)
        self.graph.update_state("GREETING", [], reset=True)

        tf = ttk.Frame(right)
        tf.pack(fill=tk.BOTH, expand=False, pady=(10, 0))
        self.log = tk.Text(tf, height=13, wrap=tk.WORD, font=("DejaVu Sans", 10), bg="white", fg=INK,
                           relief=tk.FLAT, highlightthickness=1, highlightbackground="#d9dee4",
                           padx=8, pady=6, state=tk.DISABLED)
        sb = ttk.Scrollbar(tf, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.log.pack(fill=tk.BOTH, expand=True)
        self.log.tag_configure("bot", foreground=ACCENT)
        self.log.tag_configure("user", foreground=INK, font=("DejaVu Sans", 10, "bold"))
        self.log.tag_configure("sys", foreground=MUTED, font=("DejaVu Sans", 8))

        ef = ttk.Frame(right)
        ef.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(ef, text="Statt sprechen tippen:", style="Muted.TLabel").pack(side=tk.LEFT)
        self.entry = ttk.Entry(ef, font=("DejaVu Sans", 10))
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.entry.bind("<Return>", lambda e: self.send_typed())
        ttk.Button(ef, text="Senden", command=self.send_typed).pack(side=tk.LEFT)

    # ---------------------------------------------------------------- Modelle
    def _load_models(self):
        try:
            from tts import Speaker
            self.ui.put(("status", "Lade Stimme …"))
            self.speaker = Speaker(self.args.voice, rate=self.args.rate, enabled=not self.args.no_tts)
            if not self.args.no_mic:
                from asr import Listener
                self.ui.put(("status", f"Lade Whisper '{self.args.model}' …"))
                dev = int(self.args.device) if self.args.device and self.args.device.isdigit() else self.args.device
                self.listener = Listener(
                    model=self.args.model, device=dev, pause_s=self.args.pause,
                    on_final=self._on_heard,
                    on_partial=lambda t: self.ui.put(("partial", t)),
                    on_level=lambda db: self.ui.put(("level", db)),
                    on_busy=lambda b: self.ui.put(("mode", "thinking" if b else "listening")))
                self.listener.start()
            self.ui.put(("ready",))
        except Exception as e:
            self.ui.put(("status", f"Fehler: {e}"))
            raise

    # ---------------------------------------------------------------- Ereignisse
    def _on_heard(self, text):
        """ASR-Thread: fertige Äußerung → sofort taub schalten (Halbduplex) → Dialog."""
        self.listener.pause()
        self.events.put(("utterance", text))

    def start_call(self):
        if not self.in_call:
            self.events.put(("call",))

    def hang_up(self):
        if self.in_call:
            self.events.put(("hangup",))

    def send_typed(self):
        text = self.entry.get().strip()
        if text and self.in_call:
            self.entry.delete(0, tk.END)
            if self.listener:
                self.listener.pause()
            self.events.put(("utterance", text))

    def quit(self):
        if self.listener:
            self.listener.stop()
        if self.speaker:
            self.speaker.stop()
        self.root.destroy()

    # ---------------------------------------------------------------- Dialog-Thread
    def _say(self, prompts):
        self.ui.put(("mode", "speaking"))
        for p in prompts:
            self.ui.put(("log", "bot", p))
            self.speaker.speak(p)
        time.sleep(0.25)    # Nachhall abklingen lassen, bevor das Mikrofon wieder offen ist

    def _after_turn(self):
        self.ui.put(("graph", self.dm.state, list(self.dm.path), False))
        if self.dm.ended:
            self.in_call = False
            self.ui.put(("mode", "idle"))
            self.ui.put(("log", "sys", "— Anruf beendet —"))
            self.ui.put(("call_btn", True))
        elif self.feed:
            self.ui.put(("mode", "listening"))
            time.sleep(1.0)
            line = self.feed.pop(0)
            self.events.put(("utterance", line))
        else:
            self.ui.put(("mode", "listening"))
            if self.listener:
                self.listener.resume()

    def _dialog_loop(self):
        while True:
            ev = self.events.get()
            if ev[0] == "call":
                self.in_call = True
                self.ui.put(("call_btn", False))
                self.ui.put(("log", "sys", f"— Anruf {time.strftime('%H:%M:%S')} —"))
                prompts = self.dm.start()
                self.ui.put(("graph", "GREETING", [], True))
                self._say(prompts)
                self.ui.put(("graph", self.dm.state, list(self.dm.path), False))
                self._after_turn()
            elif ev[0] == "utterance" and self.in_call:
                text = ev[1]
                self.ui.put(("log", "user", text))
                self.ui.put(("mode", "thinking"))
                state_before = self.dm.state
                prompts = self.dm.handle(text)
                self.ui.put(("log", "sys", f"NLU: {self.dm.last_nlu}   ·   {state_before} → {self.dm.state}"))
                self.ui.put(("graph", self.dm.state, list(self.dm.path), False))
                self._say(prompts)
                self._after_turn()
            elif ev[0] == "hangup" and self.in_call:
                if self.listener:
                    self.listener.pause()
                self.dm.state = "END"
                self.dm.path = []
                self._after_turn()

    # ---------------------------------------------------------------- Tk-Thread
    def _poll(self):
        try:
            while True:
                msg = self.ui.get_nowait()
                kind = msg[0]
                if kind == "status":
                    self.status.configure(text=msg[1])
                elif kind == "ready":
                    self.call_btn.configure(state=tk.NORMAL)
                    self.status.configure(text=STATE_TEXT["idle"])
                    if self.args.autostart:
                        self.start_call()
                elif kind == "mode":
                    if msg[1] == "listening" and not self.in_call:
                        continue
                    self.avatar.mode = msg[1]
                    self.status.configure(text=STATE_TEXT[msg[1]], foreground=STATE_COLORS[msg[1]])
                elif kind == "level":
                    db = msg[1]
                    self.level["value"] = max(0, db + 70)        # −70 … −10 dB
                    self.level_txt.configure(text=f"{db:5.1f} dB")
                elif kind == "partial":
                    self.partial.configure(text=f"… {msg[1]}" if msg[1] else "")
                elif kind == "log":
                    self._log(msg[1], msg[2])
                elif kind == "graph":
                    self.graph.update_state(msg[1], msg[2], reset=msg[3])
                elif kind == "appointments":
                    self._refresh_appointments()
                elif kind == "call_btn":
                    self.call_btn.configure(state=tk.NORMAL if msg[1] else tk.DISABLED)
        except queue.Empty:
            pass
        self.root.after(50, self._poll)

    def _log(self, who, text):
        self.log.configure(state=tk.NORMAL)
        prefix = {"bot": "🤖 Assistent: ", "user": "👤 Anrufer:   ", "sys": "      "}[who]
        self.log.insert(tk.END, prefix + text + "\n", who)
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)

    @staticmethod
    def _status_text(a):
        if a["status"] == "booked":
            return "gebucht"
        if a["status"] == "cancelled":
            return "verschoben" if "verschoben" in a.get("cancellationReason", {}).get("text", "") else "abgesagt"
        return a["status"]

    def _refresh_appointments(self):
        self.tree.delete(*self.tree.get_children())
        for a in sorted(self.store.all(), key=lambda a: a["start"]):
            d = self.store.day_of(a)
            self.tree.insert("", tk.END, values=(nlu.show_date(d, self.store.time_of(a)),
                                                 a["participant"][0]["actor"]["display"],
                                                 self._status_text(a)),
                             tags=(a["status"],))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-M", "--model", default="small", help="Whisper-Modell (Standard: small)")
    p.add_argument("-d", "--device", help="Mikrofon (Nummer oder Namensteil, siehe ../whisper/live.py --list)")
    p.add_argument("--voice", help="Piper-Stimme (.onnx), Standard: de_DE-thorsten-medium")
    p.add_argument("--rate", type=float, default=1.0, help="Sprechtempo (1.0 = normal)")
    p.add_argument("--pause", type=float, default=0.8, help="Sprechpause in s, die eine Äußerung beendet")
    p.add_argument("--no-mic", action="store_true", help="ohne Spracherkennung, nur Texteingabe")
    p.add_argument("--no-tts", action="store_true", help="ohne Sprachausgabe")
    p.add_argument("--autostart", action="store_true", help="Anruf sofort nach dem Laden starten")
    p.add_argument("--store", help="andere Termindatei statt appointments.json")
    p.add_argument("--feed", help="Testmodus: Anruferäußerungen zeilenweise aus Datei einspeisen")
    args = p.parse_args()
    root = tk.Tk()
    App(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
