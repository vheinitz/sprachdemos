"""TTS→ASR-Schleife: Trainingsdaten mit echten Erkennungsfehlern erzeugen.

Template-Sätze (Ast 4) werden mit Piper vertont – abwechselnd zwei Stimmen und
verschiedene Sprechtempi – und dann von Whisper wieder erkannt. Was herauskommt, ist
genau der Text, den die NLU im Betrieb sehen würde: mit Verhörern („Dermin“), anders
geschriebenen Zahlen und verschluckten Wörtern. Diese Paare (Original-Intent,
ASR-Text) sind bessere Trainingsdaten als saubere Sätze.

Grenze: Synthetische Stimmen sind deutlicher als echte Anrufer oder Kinder – die
Fehlerrate ist eine Untergrenze. Echte Aufnahmen bleiben unersetzlich.
"""
META = {
    "title": "TTS → ASR-Schleife (Daten mit ASR-Fehlern)",
    "group": "K", "order": 10,
    "summary": "Kombination aus Template-Generator, Piper und Whisper: erzeugt Sätze, vertont sie mit "
               "thorsten/kerstin in verschiedenen Tempi, erkennt sie mit Whisper und misst die "
               "Wortfehlerrate (WER) je Satz. Listet die häufigsten Verwechslungen und speichert die "
               "Paare als Trainingsdaten (data/nlu_asr.jsonl). Option --n 30 für mehr Sätze, "
               "--model base für ein kleineres Whisper-Modell (mehr Fehler).",
    "combines": ["Template-Generator", "Piper TTS", "faster-whisper", "WER"],
    "technik": ["WER", "Levenshtein-Alignment", "synthetic speech data", "ASR error simulation"],
    "links": [("Piper (GitHub)", "https://github.com/rhasspy/piper"),
              ("faster-whisper (GitHub)", "https://github.com/SYSTRAN/faster-whisper"),
              ("jiwer – WER-Berechnung in Python", "https://github.com/jitsi/jiwer")],
    "search": ["word error rate", "TTS augmentation for spoken language understanding"],
    "requires": ["faster_whisper", "piper"],
}

import json
import random
import re
import sys
import time
from collections import Counter

import common
from common import say
import _nlu_data as D
from _templates import generate

N = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 12
MODEL = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "small"
VOICES = ["de_DE-thorsten-medium", "de_DE-kerstin-low"]


def norm(s):
    return re.sub(r"[^\wäöüß ]", " ", s.lower()).split()


def align(ref, hyp):
    """Levenshtein auf Wortebene mit Rückverfolgung → (Fehlerzahl, Liste der Operationen)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                ops.append(("ersetzt", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append(("fehlt", ref[i - 1], "")); i -= 1
        else:
            ops.append(("eingefügt", "", hyp[j - 1])); j -= 1
    return d[n][m], ops[::-1]


rnd = random.Random(5)
pool = generate(D.GRAMMAR, per_intent=40, seed=11)
rnd.shuffle(pool)
# gleichmäßig über Intents verteilen
picked, per = [], Counter()
for d in pool:
    if per[d["intent"]] < max(1, N // len(D.INTENTS) + 1) and len(picked) < N:
        picked.append(d); per[d["intent"]] += 1

say(f"{len(picked)} Sätze · Stimmen {', '.join(VOICES)} · Tempo 0,8–1,2 · Whisper {MODEL}\n")
common.whisper(MODEL)
errors, rows, tot_err, tot_words = Counter(), [], 0, 0
t0 = time.perf_counter()
for k, d in enumerate(picked):
    voice = VOICES[k % 2]
    rate = rnd.choice([0.8, 1.0, 1.2])
    audio, sr = common.synth(d["text"], voice, rate)
    hyp, _, _ = common.transcribe(common.resample(audio, sr), size=MODEL)
    ref_w, hyp_w = norm(d["text"]), norm(hyp)
    e, ops = align(ref_w, hyp_w)
    tot_err += e
    tot_words += len(ref_w)
    for op in ops:
        errors[op] += 1
    say(f"[{d['intent']:<10}] {voice.split('-')[1]:<8} {rate:.1f}  WER {e / max(1, len(ref_w)):4.0%}")
    say(f"   gesagt:   {d['text']}")
    if e:
        say(f"   erkannt:  {hyp}")
    rows.append({"text": hyp, "intent": d["intent"], "original": d["text"], "voice": voice, "rate": rate})

say(f"\nGesamt-WER {tot_err / tot_words:.1%} über {tot_words} Wörter · {time.perf_counter() - t0:.0f} s")
say("Häufigste Abweichungen:")
for (kind, a, b), c in errors.most_common(10):
    say(f"  {c}× {kind}: {a!r} -> {b!r}" if kind == "ersetzt" else f"  {c}× {kind}: {(a or b)!r}")
say("Hinweis: Zahlenschreibweisen (fünfzehnten ↔ 15.) zählen hier als Fehler, obwohl die NLU sie "
    "versteht – eine echte Auswertung normalisiert Zahlen vorher.")

path = common.DATA / "nlu_asr.jsonl"
with open(path, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
say(f"\nGespeichert als Trainingsdaten: {path}")
