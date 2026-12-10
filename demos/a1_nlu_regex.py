"""Regex-NLU: Intent- und Slot-Erkennung mit regulären Ausdrücken, Regeln sichtbar gemacht.

Wie im Prototyp archive/termin/nlu.py: Jeder Intent hat Muster, Slots (date, time) werden
mit eigenen Mustern herausgezogen. Die Demo zeigt pro Eingabe, welche Regel mit welchem
Textstück gegriffen hat. Die Beispiel-Buttons enthalten die drei Fehler aus dem Review –
mit dem Häkchen „korrigierte Regeln“ sieht man die Korrektur. Genau diese Art Fehler ist der
Grund, über gelernte Klassifikatoren nachzudenken (Wissenskarte Ast 3).
"""
META = {
    "title": "NLU: Regex-Intents und Slots",
    "group": 1, "order": 4,
    "summary": "Regelbasierte Sprachverstehens-Stufe: Intents (Termin vereinbaren/absagen/ändern, Labor, "
               "Verabschiedung), Ja/Nein und Slots Datum/Uhrzeit. Zeigt, welche Regel gegriffen hat. "
               "Beispiele mit den bekannten Schwächen: „Wochenende“ legt auf (ende ohne \\b), „Ja, ich "
               "kann nicht kommen“ wird deny, „um 10.12 Uhr“ wird ein Datum.",
    "technik": ["NLU", "Intent", "Slot", "Regex", "Wortgrenze \\b", "SRGS/SISR-Analogie"],
    "links": [("Python re – Dokumentation", "https://docs.python.org/3/library/re.html"),
              ("W3C SISR (Semantik zu Grammatiken)", "https://www.w3.org/TR/semantic-interpretation/")],
    "search": ["intent classification slot filling", "regex word boundary"],
    "requires": [],
    "gui": True,
}

import sys
import tkinter as tk
from datetime import date
from tkinter import ttk

import _nlu

EXAMPLES = [
    ("Ich möchte einen Termin am 15. Dezember um 10 Uhr", "mixed initiative: Intent + Datum + Uhrzeit in einem Satz"),
    ("Kann ich meinen Termin verschieben?", "reschedule"),
    ("Ich möchte meinen Termin absagen", "zwei Intents passen (book + cancel) – Priorität im Dialogmanager entscheidet"),
    ("Liegen meine Laborergebnisse schon vor?", "lab_result_inquiry"),
    ("Am Wochenende passt es mir", "FEHLER: goodbye-Muster 'ende' ohne \\b trifft 'Wochen-ende' → Assistent legt auf"),
    ("Ja, ich kann nicht kommen", "FEHLER: DENY enthält 'nicht' und steht zuletzt → deny statt Absage"),
    ("Geht es um 10.12 Uhr?", "FEHLER: 'TT.MM' ohne Kontext → 10. Dezember statt Uhrzeit"),
    ("am einundzwanzigsten Januar", "Ordinalzahl als Wort (Whisper schreibt manchmal Wörter)"),
    ("Guten Morgen", "kein Datum: 'morgen' nur ohne 'guten'"),
]
WHY = {
    "Am Wochenende passt es mir": "Korrektur: \\bende\\b – Wortgrenzen um jedes Schlüsselwort.",
    "Ja, ich kann nicht kommen": "Korrektur: 'nicht' allein ist kein Nein; DENY nur am Satzanfang/-ende. "
                                 "Zusätzlich erkennt eine Absage-Regel 'kann … nicht kommen'.",
    "Geht es um 10.12 Uhr?": "Korrektur: erst Uhrzeit suchen; Datumstreffer innerhalb 'um … Uhr' verwerfen.",
}

root = tk.Tk()
root.title("Regex-NLU")
frm = ttk.Frame(root, padding=8)
frm.pack(fill="both", expand=True)
ent = ttk.Entry(frm, font=("TkDefaultFont", 13), width=70)
ent.pack(fill="x")
fixed = tk.BooleanVar(value=False)
row = ttk.Frame(frm)
row.pack(fill="x", pady=4)
ttk.Button(row, text="Analysieren", command=lambda: analyse()).pack(side="left")
ttk.Checkbutton(row, text="korrigierte Regeln", variable=fixed, command=lambda: analyse()).pack(side="left", padx=10)
ttk.Label(row, text=f"Bezugsdatum heute: {date.today():%d.%m.%Y}", foreground="#666").pack(side="right")
ent.bind("<Return>", lambda e: analyse())

ex = ttk.LabelFrame(frm, text="Beispiele", padding=4)
ex.pack(fill="x", pady=4)
for i, (s, _) in enumerate(EXAMPLES):
    ttk.Button(ex, text=s, command=lambda s=s: (ent.delete(0, "end"), ent.insert(0, s), analyse())).grid(
        row=i // 3, column=i % 3, sticky="ew", padx=2, pady=2)
for c in range(3):
    ex.columnconfigure(c, weight=1)

out = tk.Text(frm, height=18, font=("DejaVu Sans Mono", 11), wrap="word")
out.pack(fill="both", expand=True)
out.tag_configure("h", font=("DejaVu Sans Mono", 11, "bold"))
out.tag_configure("bad", foreground="#c92a2a")
out.tag_configure("ok", foreground="#2f9e44")
out.tag_configure("dim", foreground="#666")


def analyse():
    s = ent.get()
    r = _nlu.parse(s, fixed=fixed.get())
    out.delete("1.0", "end")
    out.insert("end", "Ergebnis\n", "h")
    out.insert("end", f"  intents : {sorted(r.intents) or '-'}\n")
    out.insert("end", f"  affirm  : {r.affirm}    deny: {r.deny}\n")
    out.insert("end", f"  date    : {_nlu.show_date(r.date) if r.date else '-'}"
                      f"{'   (TTS: ' + _nlu.say_date(r.date, r.time) + ')' if r.date else ''}\n")
    out.insert("end", f"  time    : {r.time or '-'}\n\n")
    out.insert("end", "Gegriffene Regeln (Slot/Intent · Regel · Textstück)\n", "h")
    for what, name, frag in r.rules:
        tag = "bad" if "!" in name else ""
        out.insert("end", f"  {what:22s} {name:28s} '{frag}'\n", tag)
    if not r.rules:
        out.insert("end", "  keine → im Dialog wäre das ein nomatch\n", "dim")
    note = next((n for t, n in EXAMPLES if t == s), "")
    if note:
        out.insert("end", f"\nHinweis: {note}\n", "bad" if note.startswith("FEHLER") else "dim")
    if s in WHY:
        out.insert("end", WHY[s] + "\n", "ok")
    return r


if "--smoke" in sys.argv:
    root.withdraw()
    def smoke():
        for s, _ in EXAMPLES:
            ent.delete(0, "end")
            ent.insert(0, s)
            for f in (False, True):
                fixed.set(f)
                r = analyse()
                print(f"{'fix' if f else 'bug'}: {s!r} -> {sorted(r.intents)} affirm={r.affirm} deny={r.deny} "
                      f"date={r.date} time={r.time}")
        print("smoke ok")
        root.destroy()
    root.after(100, smoke)
root.mainloop()
