"""FSM-Dialogmanager: Zustände, erlaubte Kanten (EDGES), assert je Übergang – mit Graph.

Der Dialogmanager entscheidet, was als Nächstes passiert. Hier ist er ein endlicher
Automat (FSM) wie im Prototyp: 9 Zustände, jede Kante steht in EDGES, _go() prüft das per
assert. Weitere Bausteine: nomatch-Zähler (3× nicht verstanden → Ende), mixed initiative
(„Termin am Freitag“ überspringt die Datumsfrage), Bestätigung vor dem Speichern.
Der Graph zeigt aktuellen Zustand (blau), besuchte Zustände (hellblau) und die Kanten des
letzten Zugs (orange). Code: demos/_fsm.py, NLU: demos/_nlu.py.
"""
META = {
    "title": "Dialogmanager: FSM mit Graph",
    "group": 1, "order": 5,
    "summary": "Endlicher Automat als Dialogmanager, wie im Termin-Prototyp: Zustände, explizite Kantenliste "
               "mit assert, nomatch-Zähler, mixed initiative und Bestätigung. Eingabe per Text; der Graph "
               "zeigt Zustand und zuletzt gegangene Kanten. Gut zum Ausprobieren, wo eine flache FSM an "
               "Grenzen stößt (Ast 2).",
    "technik": ["Dialogmanager", "FSM", "EDGES", "assert", "nomatch", "mixed initiative", "explizite Bestätigung"],
    "links": [("W3C VoiceXML 2.0 (nomatch, noinput, form)", "https://www.w3.org/TR/voicexml20/"),
              ("pytransitions – FSM-Bibliothek für Python", "https://github.com/pytransitions/transitions")],
    "search": ["finite state dialogue management", "system-initiative vs mixed-initiative dialogue"],
    "requires": [],
    "gui": True,
}

import math
import sys
import tkinter as tk
from tkinter import ttk

from _fsm import EDGES, POS, STATES, DialogManager

root = tk.Tk()
root.title("FSM-Dialogmanager")
root.geometry("1200x760")
pw = ttk.PanedWindow(root, orient="horizontal")
pw.pack(fill="both", expand=True)
cv = tk.Canvas(pw, bg="white", width=700)
pw.add(cv, weight=3)
right = ttk.Frame(pw, padding=6)
pw.add(right, weight=2)
log = tk.Text(right, wrap="word", font=("TkDefaultFont", 11), width=50)
log.pack(fill="both", expand=True)
log.tag_configure("bot", foreground="#1c63c7")
log.tag_configure("user", font=("TkDefaultFont", 11, "bold"))
log.tag_configure("dim", foreground="#888", font=("TkDefaultFont", 9))
ent = ttk.Entry(right, font=("TkDefaultFont", 12))
ent.pack(fill="x", pady=4)
row = ttk.Frame(right)
row.pack(fill="x")
ttk.Button(row, text="Senden", command=lambda: send()).pack(side="left")
ttk.Button(row, text="Neues Gespräch", command=lambda: new_call()).pack(side="left", padx=6)
ent.bind("<Return>", lambda e: send())
ttk.Label(right, text="Probieren: „Termin am Freitag um 9 Uhr“ (mixed initiative), „Sonntag“, "
                      "„Nein, lieber Mittwoch“, „absagen“, dreimal Unsinn (nomatch)", wraplength=420,
          foreground="#666").pack(anchor="w", pady=4)

dm: DialogManager
visited: set = set()
BW, BH = 104, 40


def box(s, w, h):
    x, y = POS[s]
    return x * w, y * h


def clip(x1, y1, x2, y2):
    """Linie am Kastenrand des Zielknotens abschneiden, damit die Pfeilspitze sichtbar bleibt."""
    dx, dy = x2 - x1, y2 - y1
    if dx == dy == 0:
        return x2, y2
    t = min(BW / 2 / abs(dx) if dx else 9e9, BH / 2 / abs(dy) if dy else 9e9)
    return x2 - dx * t, y2 - dy * t


def draw():
    cv.delete("all")
    w, h = cv.winfo_width() or 700, cv.winfo_height() or 700
    hot = set(dm.path)
    for a, b in sorted(EDGES):
        x1, y1 = box(a, w, h)
        x2, y2 = box(b, w, h)
        col, wid = ("#e8590c", 3) if (a, b) in hot else ("#c8ccd2", 1)
        if a == b:                                       # Schleife: kleiner Bogen oberhalb
            cv.create_arc(x1 - 20, y1 - BH / 2 - 26, x1 + 20, y1 - BH / 2 + 6, start=-30, extent=240,
                          style="arc", outline=col, width=wid)
            continue
        # Hin- und Rückkante parallel versetzen; Normale aus sortiertem Paar, sonst liegen beide übereinander
        p, q = sorted([(a, (x1, y1)), (b, (x2, y2))])
        nx, ny = q[1][1] - p[1][1], -(q[1][0] - p[1][0])
        ln = math.hypot(nx, ny) or 1
        off = 5 if (b, a) in EDGES else 0
        sgn = 1 if a == p[0] else -1
        ox, oy = nx / ln * off * sgn, ny / ln * off * sgn
        ex, ey = clip(x1 + ox, y1 + oy, x2 + ox, y2 + oy)
        sx, sy = clip(x2 + ox, y2 + oy, x1 + ox, y1 + oy)
        cv.create_line(sx, sy, ex, ey, fill=col, width=wid, arrow="last", arrowshape=(9, 11, 4))
    for s, label in STATES.items():
        x, y = box(s, w, h)
        fill = "#2b6cb0" if s == dm.state else "#dce8f7" if s in visited else "#f1f3f5"
        cv.create_rectangle(x - BW / 2, y - BH / 2, x + BW / 2, y + BH / 2, fill=fill, outline="#495057")
        cv.create_text(x, y, text=label, fill="white" if s == dm.state else "black", font=("TkDefaultFont", 9),
                       justify="center")
    cv.create_text(8, h - 10, anchor="w", fill="#666",
                   text=f"Zustand: {dm.state}   nomatch: {dm.nomatch}/3   Kanten: {len(EDGES)}   "
                        "orange = letzter Zug")


def bot(lines):
    for s in lines:
        log.insert("end", "Assistent: " + s + "\n", "bot")


def new_call():
    global dm, visited
    dm = DialogManager()
    visited = set()
    log.delete("1.0", "end")
    bot(dm.start())
    visited.update(s for e in dm.path for s in e)
    draw()


def send(text=None):
    text = text if text is not None else ent.get().strip()
    ent.delete(0, "end")
    if not text or dm.ended:
        return
    log.insert("end", "Anrufer: " + text + "\n", "user")
    lines = dm.handle(text)
    n = dm.last_nlu
    log.insert("end", f"   NLU: {sorted(n.intents)} ja={n.affirm} nein={n.deny} date={n.date} time={n.time}  ·  "
                      + (" → ".join([dm.path[0][0]] + [b for _, b in dm.path]) if dm.path else "bleibt") + "\n", "dim")
    bot(lines)
    log.see("end")
    visited.update(s for e in dm.path for s in e)
    draw()


cv.bind("<Configure>", lambda e: draw())
new_call()
if "--smoke" in sys.argv:
    root.withdraw()
    def smoke():
        for u in ["Ich möchte einen Termin am Freitag um 9 Uhr", "Nein, lieber am Mittwoch", "ja",
                  "Termin absagen", "ja", "nein danke"]:
            send(u)
            print(f"{u!r:45} -> {dm.state}  {dm.path}")
        print("smoke ok")
        root.destroy()
    root.after(100, smoke)
root.mainloop()
