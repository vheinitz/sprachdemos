"""ROVER: mehrere Erkenner, Wortfolgen alignieren, pro Position abstimmen.

ROVER (Recognizer Output Voting Error Reduction, Fiscus 1997, NIST) kombiniert die
Ausgaben mehrerer Spracherkenner: Die Hypothesen werden zu einem Wortgitter (word
transition network) aligniert, dann wird an jeder Position abgestimmt – per Mehrheit oder
gewichtet mit der Wort-Konfidenz. Fehler, die nur ein Modell macht, fallen heraus.

Vereinfachung hier: Alle Hypothesen werden auf die Hypothese des größten Modells
(Pivot) aligniert (difflib, Levenshtein-artig); Einfügungen gegenüber dem Pivot werden
mitgezählt, wenn eine Mehrheit sie enthält. Auf der CPU ist ROVER teuer: Die Rechenzeit
ist die Summe aller Modelle (oder man braucht mehrere Kerne parallel).
"""
META = {
    "title": "ROVER: Abstimmung mehrerer Modelle",
    "group": 7, "order": 4,
    "summary": "Transkribiert dieselbe Aufnahme mit Whisper base, small und large-v3-turbo, aligniert die Wortfolgen "
               "und stimmt je Position ab – einfache Mehrheit und mit Wort-Konfidenz gewichtet. Zeigt das "
               "Wortgitter, das Ergebnis im Vergleich zu den Einzelmodellen, die Wortfehlerrate gegen den "
               "Solltext und die Rechenzeit (Summe aller Modelle). Argument --klein: tiny/base/small – dann überstimmen zwei schwache Modelle das gute.",
    "technik": ["ROVER", "system combination", "word transition network", "Alignment", "WER", "Konfidenzgewicht"],
    "links": [("faster-whisper", "https://github.com/SYSTRAN/faster-whisper")],
    "search": ["ROVER Fiscus 1997 recognizer output voting error reduction", "word error rate Levenshtein"],
    "requires": ["faster_whisper"],
    "mic": True,
    "download": "base ~145 MB, large-v3-turbo ~1,6 GB; mit --klein tiny ~75 MB",
}

import difflib
import re
import sys
import time
from collections import defaultdict

import common
from common import say

# Standard: base, small, large-v3-turbo. --klein: tiny, base, small (schneller) – zeigt, dass ROVER
# ähnlich starke Systeme braucht; sind zwei von drei deutlich schwächer, überstimmen sie das gute.
KLEIN = "--klein" in sys.argv
MODELS = ["tiny", "base", "small"] if KLEIN else ["base", "small", "large-v3-turbo"]


def norm(w):
    return re.sub(r"[^\wäöüß]", "", w.lower())


def wer(ref, hyp):
    """Wortfehlerrate = (Ersetzungen + Löschungen + Einfügungen) / Wörter der Referenz."""
    r, h = ref.split(), hyp.split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def hypothesis(size, audio):
    t = time.time()
    # vad_filter: Whisper nur auf Sprachabschnitte – ohne das halluziniert base in den Pausen
    # der stockenden Aufnahme Endlosschleifen („will will will …“)
    _, segs, _ = common.transcribe(audio, size=size, word_timestamps=True, vad_filter=True)
    words = [(norm(w.word), w.probability) for s in segs for w in s.words if norm(w.word)]
    # Schutz gegen Wiederholungsschleifen: mehr als 2 gleiche Wörter hintereinander verwerfen
    words = [w for i, w in enumerate(words) if i < 2 or not (w[0] == words[i - 1][0] == words[i - 2][0])]
    return words, time.time() - t


def rover(hyps, pivot):
    """hyps: {modell: [(wort, p)]}. Liefert Slots: Liste von {modell: (wort|'', p)}."""
    ref = hyps[pivot]
    slots = [{pivot: w} for w in ref]
    inserts = defaultdict(dict)                 # Einfügungen vor Pivot-Position i
    for m, h in hyps.items():
        if m == pivot:
            continue
        sm = difflib.SequenceMatcher(a=[w for w, _ in ref], b=[w for w, _ in h], autojunk=False)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op in ("equal", "replace"):
                for k in range(i2 - i1):
                    slots[i1 + k][m] = h[j1 + k] if j1 + k < j2 else ("", 0.5)
                if op == "replace" and (j2 - j1) > (i2 - i1):
                    inserts[i2][m] = h[j1 + (i2 - i1):j2]
            elif op == "delete":
                for k in range(i1, i2):
                    slots[k][m] = ("", 0.5)     # Modell hat hier kein Wort
            elif op == "insert":
                inserts[i1][m] = h[j1:j2]
    # Einfügungen als eigene Slots, alle anderen Modelle stimmen dort für "nichts"
    out = []
    for i in range(len(slots) + 1):
        if i in inserts:
            for k in range(max(len(v) for v in inserts[i].values())):
                slot = {m: (inserts[i][m][k] if m in inserts[i] and k < len(inserts[i][m]) else ("", 0.5))
                        for m in hyps}
                out.append(slot)
        if i < len(slots):
            out.append(slots[i])
    return out


def vote(slot, weighted):
    score = defaultdict(float)
    for m, (w, p) in slot.items():
        score[w] += p if weighted else 1.0
    return max(score.items(), key=lambda kv: kv[1])[0]


if "--mic" in sys.argv or [a for a in sys.argv[1:] if not a.startswith("-")]:
    audio, src = common.audio_from_args()
    inputs = [(src, audio, None)]
else:
    inputs = [(common.sample_text(n), common.read_wav(common.sample(n)), common.sample_text(n))
              for n in ("stockend", "absagen", "schoen")]

for src, audio, ref in inputs:
    say(f"=== {src}")
    hyps, total = {}, 0.0
    for m in MODELS:
        hyps[m], dt = hypothesis(m, audio)
        total += dt
    slots = rover(hyps, pivot=MODELS[-1])
    say("Wortgitter (Spalte = Position, '-' = kein Wort, ROVER = gewichtete Abstimmung):")
    rows = {m: [s.get(m, ("", 0))[0] or "-" for s in slots] for m in MODELS}
    rows["ROVER"] = [vote(s, True) or "-" for s in slots]
    widths = [max(len(rows[r][i]) for r in rows) for i in range(len(slots))]
    for start in range(0, len(slots), 8):                 # in Blöcken zu 8 Spalten, damit es lesbar bleibt
        for r, cells in rows.items():
            say(f"  {r:14s} " + " | ".join(c.ljust(widths[start + i]) for i, c in enumerate(cells[start:start + 8])))
        say("")
    maj = " ".join(w for w in (vote(s, False) for s in slots) if w)
    wgt = " ".join(w for w in (vote(s, True) for s in slots) if w)
    refn = " ".join(norm(w) for w in ref.split() if norm(w)) if ref else None
    say("")
    for name, text in [(m, " ".join(w for w, _ in hyps[m])) for m in MODELS] + [("Mehrheit", maj), ("gewichtet", wgt)]:
        say(f"  {name:14s} {text}" + (f"   (WER {wer(refn, text):.0%})" if refn else ""))
    if refn:
        say(f"  {'Soll':14s} {refn}")
    say(f"  Rechenzeit gesamt {total:.1f} s (Summe der drei Modelle)\n")

if KLEIN:
    say("Beobachtung: Bei der stockenden Aufnahme versagen tiny und base – die Mehrheit überstimmt dann")
    say("das bessere small. ROVER lohnt sich nur mit ähnlich guten Systemen (ohne --klein).")
else:
    say("Beobachtung: Verschiedene Fehler (Elena/Lina/Lena) werden überstimmt; bei gleichen Fehlern")
    say("zweier Modelle (mal einen statt meinen) gewinnt der Fehler – Mehrheit ist nicht Wahrheit.")
say("Hinweis: Zahlen werden von Whisper als Ziffern geschrieben (15 statt fünfzehn) und zählen")
say("hier als Fehler. ROVER hilft vor allem, wenn die Modelle unterschiedliche Fehler machen;")
say("machen alle denselben Fehler (z. B. „Dermin“), kann auch die Abstimmung ihn nicht beheben.")
