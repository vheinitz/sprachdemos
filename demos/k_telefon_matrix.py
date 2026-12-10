"""Telefonkanal × Erkennung × NLU: Welche Strecke verdirbt welchen Slot?

Kombiniert die Kanalsimulation (_telefon.py) mit Whisper, Whisper-initial_prompt (Ast 5)
und der Regex-NLU (_nlu.py, Ast 1). Für jede Aufnahme und jede Kanalbedingung:
  WER     – gegenüber dem Transkript des unverfälschten Originals (misst nur den Kanal,
            nicht Whispers Eigenheiten wie „fünfzehnten“ → „15.“)
  Intent  – stimmt die erkannte Absicht? Soll = NLU auf dem *gesprochenen* Satztext
            (nicht auf dem Original-Transkript – das enthält schon Whisper-Fehler wie „Dermin“,
            und eine Korrektur durch den Prompt würde sonst als Fehler zählen)
  Datum   – stimmt der Slot date? (das, worauf es in der Praxis ankommt)
jeweils ohne und mit initial_prompt („Telefonat mit der Arztpraxis … Dezember …“).

Merke: Ein falscher Monat bei richtigem Intent ist gefährlicher als ein nomatch – deshalb
liest der Prototyp jedes Datum vor und lässt es bestätigen (BOOK_CONFIRM).

Aufruf: k_telefon_matrix.py [--schnell]   (--schnell: nur 4 Bedingungen)
"""
META = {
    "title": "Telefonkanal-Matrix: Codec × Whisper × NLU",
    "group": "K", "order": 6,
    "summary": "Schickt die Testaufnahmen durch 9 Telefon-Bedingungen (Codecs, Paketverlust, Rauschen) und "
               "misst je Bedingung WER, ob Intent und Datums-Slot noch stimmen – ohne und mit Whisper-initial_prompt. "
               "Zeigt, welche Strecke welchen Slot verdirbt (z. B. Dezember → September) und wie viel ein "
               "Domänen-Prompt zurückholt. Laufzeit etwa 2–3 Minuten.",
    "combines": ["Telefonkanal-Simulation", "faster-whisper", "initial_prompt", "Regex-NLU (Intent/Slot)"],
    "technik": ["Kanalsimulation", "WER", "slot accuracy", "initial_prompt", "Robustheit"],
    "links": [("ITU-T G.191 Software Tool Library", "https://www.itu.int/rec/T-REC-G.191"),
              ("faster-whisper", "https://github.com/SYSTRAN/faster-whisper")],
    "search": ["telephone channel speech recognition robustness", "slot error rate spoken language understanding"],
    "requires": ["faster_whisper", "av", "scipy"],
}

import sys
import time
from datetime import date

import _nlu
import _telefon as T
import common
from common import say

TODAY = date(2026, 12, 8)          # wie in den Tests des Prototyps (Dienstag)
PROMPT = ("Telefonat mit der Arztpraxis. Ich möchte einen Termin vereinbaren, ändern oder absagen. "
          "Laborergebnis. Am 15. Dezember. Nächsten Montag. Freitag.")
SAMPLES = ["termin", "stockend", "absagen", "labor"]

BEDINGUNGEN = [
    ("Headset (Original)", None),
    ("G.711 A-law", T.Kanal(codec="G.711 A-law 64 kbit/s")),
    ("G.722 HD Voice", T.Kanal(codec="G.722 64 kbit/s (HD Voice)")),
    ("AMR-NB 12,2", T.Kanal(codec="AMR-NB 12,2 kbit/s")),
    ("AMR-NB 4,75", T.Kanal(codec="AMR-NB 4,75 kbit/s")),
    ("Opus 8k NB", T.Kanal(codec="Opus 8 kbit/s (NB)")),
    ("G.711 + 15 % Verlust", T.Kanal(codec="G.711 A-law 64 kbit/s", verlust=0.15)),
    ("G.711 + SNR 15 dB", T.Kanal(codec="G.711 A-law 64 kbit/s", snr_db=15)),
    ("AMR 4,75 + 10 % + 10 dB", T.Kanal(codec="AMR-NB 4,75 kbit/s", verlust=0.10, snr_db=10)),
]
if "--schnell" in sys.argv:
    BEDINGUNGEN = [BEDINGUNGEN[i] for i in (0, 1, 4, 8)]


# Wie im Prototyp entscheidet bei mehreren Treffern die Priorität (dialog.py: cancel > reschedule > book > lab)
PRIO = ["cancel_appointment", "reschedule_appointment", "book_appointment", "lab_result_inquiry", "goodbye"]


def nlu_key(text):
    r = _nlu.parse(text, today=TODAY, fixed=True)
    top = next((i for i in PRIO if i in r.intents), "-")
    return top, r.date


audio = {k: common.read_wav(common.sample(k)) for k in SAMPLES}
say(f"{len(SAMPLES)} Aufnahmen × {len(BEDINGUNGEN)} Bedingungen × 2 (ohne/mit initial_prompt)\n")

# WER-Referenz = Transkript des Originals (misst nur den Kanal);
# Soll für Intent/Datum = NLU auf dem tatsächlich gesprochenen Text
ref = {}
for k, a in audio.items():
    txt = common.transcribe(a)[0]
    soll = common.sample_text(k).replace("...", " ")
    ref[k] = (txt, *nlu_key(soll))
    say(f"{k:9s} gesprochen: {soll}\n{'':9s} Soll: Intent {ref[k][1]}, Datum {ref[k][2]}\n"
        f"{'':9s} Whisper auf Original: {txt}")
say("")

rows = []
t0 = time.time()
for name, kanal in BEDINGUNGEN:
    for k, a in audio.items():
        x = a if kanal is None else T.simulate(a, kanal)[0]
        for mit_prompt in (False, True):
            hyp = common.transcribe(x, initial_prompt=PROMPT if mit_prompt else None)[0]
            intent, d = nlu_key(hyp)
            rows.append(dict(bed=name, sample=k, prompt=mit_prompt, hyp=hyp, wer=T.wer(ref[k][0], hyp),
                             intent_ok=intent == ref[k][1], date_ok=d == ref[k][2]))
    say(f"  {name} fertig ({time.time() - t0:.0f} s)")

say("\n" + "Bedingung".ljust(26) + "  WER ohne  WER mit   Intent ohne/mit   Datum ohne/mit")
say("-" * 84)
for name, _ in BEDINGUNGEN:
    r0 = [r for r in rows if r["bed"] == name and not r["prompt"]]
    r1 = [r for r in rows if r["bed"] == name and r["prompt"]]
    m = lambda rs, f: sum(r[f] for r in rs) / len(rs)
    say(f"{name:26s}  {m(r0, 'wer'):7.0%}  {m(r1, 'wer'):7.0%}     "
        f"{sum(r['intent_ok'] for r in r0)}/{len(r0)} / {sum(r['intent_ok'] for r in r1)}/{len(r1)}"
        f"           {sum(r['date_ok'] for r in r0)}/{len(r0)} / {sum(r['date_ok'] for r in r1)}/{len(r1)}")

say("\nFalsche Slots (Intent oder Datum anders als im gesprochenen Satz):")
for r in rows:
    if not (r["intent_ok"] and r["date_ok"]):
        hyp = r["hyp"] if len(r["hyp"]) <= 110 else r["hyp"][:100] + " …[Schleife gekürzt]"
        say(f"  [{r['bed']}{' +prompt' if r['prompt'] else ''}] {r['sample']}: „{hyp}“")

say("\nLesehilfe: Datum-Fehler bei richtigem Intent sind die gefährlichen – das System bucht "
    "selbstsicher den falschen Tag. Gegenmittel: Datum vorlesen und bestätigen lassen, bei niedriger "
    "Konfidenz explizit nachfragen (Demo „Konfidenz → Bestätigungsstrategie“), Domänen-Prompt.\n"
    "Vorsicht beim Prompt: Er enthält „Dezember“ und „Freitag“ – er holt genau diese Wörter zurück, "
    "zieht aber auch ähnlich klingende Eingaben dorthin (Bias). Mit eigenen Sätzen gegenprüfen.\n"
    "Endlosschleifen wie „Der... Der...“ sind Whisper-Halluzinationen auf zerhacktem Audio; "
    "Gegenmittel: VAD-Filter, Wiederholungserkennung, no_speech_prob/compression_ratio prüfen.")
