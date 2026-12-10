"""Gemeinsame NLU-Daten für die Demos aus Ast 3/4: Intents des Praxis-Szenarios.

TRAIN entsteht aus Templates (_templates.py, Stil Chatette/Chatito) plus einigen
handgeschriebenen Sätzen. TEST ist bewusst ANDERS formuliert: Umformulierungen,
Füllwörter, Umgangssprache und typische Whisper-Fehler („Dermin“, „Labor Ergebnis“).
Kein Testsatz steht im Training (wird beim Import geprüft) – sonst misst man Auswendiglernen.

regex_intent() ist die Regex-Grammatik des Prototyps archive/termin/nlu.py (falls
vorhanden), damit der Vergleich gegen den echten Ausgangspunkt läuft.
"""
from __future__ import annotations

import sys
from pathlib import Path

from _templates import generate

INTENTS = ["book", "reschedule", "cancel", "lab", "goodbye", "affirm", "deny"]
LABEL_DE = {"book": "Termin vereinbaren", "reschedule": "Termin verschieben", "cancel": "Termin absagen",
            "lab": "Laborergebnis", "goodbye": "Verabschiedung", "affirm": "Ja", "deny": "Nein"}

GRAMMAR = {
    "book": [
        "[{hallo|guten Tag}, ]ich {möchte|würde gern|will|hätte gern} {einen|einen neuen} Termin [@date] [{vereinbaren|machen|ausmachen|haben}]",
        "{kann|könnte} ich [@date] einen Termin {bekommen|haben|machen}",
        "ich brauche {einen Termin|einen Arzttermin|einen Untersuchungstermin} [@date] [@time]",
        "{bitte|gerne} einen Termin [@date] [@time] {eintragen|reservieren|buchen}",
        "{haben Sie|gibt es} [@date] [noch] einen {freien Termin|Termin frei}",
    ],
    "reschedule": [
        "ich {möchte|würde gern|muss} {meinen|den} Termin {verschieben|ändern|verlegen|umlegen}",
        "{kann|könnte} ich {meinen|den} Termin [@date] {verschieben|verlegen|ändern}",
        "ich {möchte|will} {meinen|den} Termin auf {Montag|den 15.12.|nächste Woche|Freitag|später} {verschieben|umbuchen}",
        "{können wir|kann man} den Termin {auf einen anderen Tag|später|früher} legen",
        "der Termin [@date] passt {mir|leider} nicht, {geht es auch|ginge auch} ein anderer Tag",
    ],
    "cancel": [
        "ich {möchte|muss|will} {meinen|den} Termin [@date] {absagen|stornieren|streichen}",
        "{bitte|können Sie} {meinen|den} Termin {löschen|absagen|stornieren}",
        "ich kann [@date] {leider |}nicht {kommen|zum Termin kommen}",
        "ich {werde|kann} den Termin [@date] nicht wahrnehmen",
        "{sagen Sie|streichen Sie} {meinen|den} Termin [bitte] ab",
    ],
    "lab": [
        "{sind|liegen} meine {Laborergebnisse|Blutwerte|Befunde|Ergebnisse} [schon] {da|vor}",
        "ich {möchte|wollte} {mein Laborergebnis|meine Blutwerte|meinen Befund} {erfahren|wissen|abfragen}",
        "{gibt es|haben Sie} schon {Ergebnisse|einen Befund|das Blutbild} [von mir]",
        "{wie sind|was sagen} meine {Blutwerte|Laborwerte|Testergebnisse}",
        "ich rufe wegen {meiner Blutuntersuchung|des Labors|der Laborwerte} an",
    ],
    "goodbye": [
        "{tschüss|auf Wiederhören|auf Wiedersehen|ciao}[ und danke]",
        "{das war's|das wäre alles|das war alles}[, {danke|vielen Dank}]",
        "{nein danke|danke}, {sonst nichts|nichts weiter|nichts mehr}",
        "{ich lege jetzt auf|dann lege ich auf}",
        "{vielen Dank|danke schön}, {schönen Tag noch|bis dann}",
    ],
    "affirm": [
        "{ja|jawohl|genau|richtig|korrekt|stimmt}",
        "{ja|ok|okay} {gerne|bitte|passt|das passt}",
        "{das ist richtig|das stimmt so|genau so|einverstanden}",
        "{passt|perfekt|super}[, danke]",
        "ja{,| } {genau|richtig|bitte}",
    ],
    "deny": [
        "{nein|nee|nö}",
        "nein{,| } {das ist falsch|das stimmt nicht|das passt nicht}",
        "{das ist falsch|stimmt nicht|nicht richtig|leider nicht}",
        "nein{,| } {lieber nicht|eher nicht|auf keinen Fall}",
        "{falsch|so nicht|das war anders gemeint}",
    ],
}

# Ein paar echte, „unregelmäßige“ Sätze, die kein Template trifft
EXTRA = [
    ("Ich hätte gern einen Termin bei Dr. Weber", "book"), ("Wann hätten Sie was frei?", "book"),
    ("Mein Termin muss leider verschoben werden", "reschedule"), ("Geht auch ein anderer Tag?", "reschedule"),
    ("Ich bin krank und kann morgen nicht", "cancel"), ("Den Termin brauche ich nicht mehr", "cancel"),
    ("Ist mein Blut schon ausgewertet?", "lab"), ("Gibt es Neuigkeiten vom Labor?", "lab"),
    ("Das war's schon", "goodbye"), ("Danke, wiederhören", "goodbye"),
    ("Ja, so machen wir das", "affirm"), ("Jo", "affirm"),
    ("Nein, ganz falsch", "deny"), ("Ne, so nicht", "deny"),
]

TRAIN = [(d["text"], d["intent"]) for d in generate(GRAMMAR, per_intent=40, seed=7)] + EXTRA

# Testset: andere Wörter/Satzbau, Füllwörter, Whisper-Fehler. Bewusst schwer.
TEST = [
    # book
    ("Äh, ich bräuchte mal einen Termin", "book"),
    ("Könnte ich nächste Woche vorbeikommen?", "book"),
    ("Ich wüsste einen Dermin am Freitag", "book"),          # echter Whisper-Fehler aus sample_stockend
    ("Haben Sie am Montag noch was frei?", "book"),
    ("Ich möchte mich gerne anmelden für eine Untersuchung", "book"),
    ("ja hallo ich wollte einen termin machen", "book"),
    # reschedule
    ("Ich muss meinen Termin auf später legen", "reschedule"),
    ("Können wir das auf Donnerstag verlegen?", "reschedule"),
    ("Also ähm der Termin am Dienstag, geht der auch eine Woche später?", "reschedule"),
    ("Ich möchte meinen Dermin ändern", "reschedule"),
    ("Kann man das umbuchen?", "reschedule"),
    # cancel
    ("Ich schaffe es morgen nicht, bitte streichen", "cancel"),
    ("Ich komme leider nicht, sorry", "cancel"),
    ("Können Sie den Termin stornieren?", "cancel"),
    ("Ähm, ich möchte absagen", "cancel"),
    ("Ich werde den Termin nicht wahrnehmen können", "cancel"),
    # lab
    ("Sind meine Werte schon zurück?", "lab"),
    ("Ich wollte nach dem Labor Ergebnis fragen", "lab"),       # Whisper trennt oft Komposita
    ("Gibt's schon was von der Blutabnahme?", "lab"),
    ("Was ist mit meinem Befund?", "lab"),
    ("Haben Sie meine Ergebnisse bekommen?", "lab"),
    # goodbye
    ("Danke, das wär's", "goodbye"),
    ("Nö danke, sonst nichts mehr", "goodbye"),
    ("Okay, tschüssi", "goodbye"),
    ("Dann bis bald, wiederhören", "goodbye"),
    # affirm
    ("Jawoll", "affirm"),
    ("Ja, genau so", "affirm"),
    ("Richtig, danke", "affirm"),
    ("Mhm, ja passt", "affirm"),
    ("Das ist korrekt", "affirm"),
    # deny
    ("Nee, das stimmt so nicht", "deny"),
    ("Nein, falsch verstanden", "deny"),
    ("Nö, lass mal", "deny"),
    ("Das passt nicht", "deny"),
    ("Ne, eher nicht", "deny"),
]

_train_texts = {t.lower() for t, _ in TRAIN}
_leak = [t for t, _ in TEST if t.lower() in _train_texts]
assert not _leak, f"Testsatz im Training: {_leak}"


def xy(data):
    return [t for t, _ in data], [y for _, y in data]


# ---------------------------------------------------------------- Regex-Baseline (Prototyp)

_TERMIN = Path(__file__).resolve().parents[2] / "archive" / "termin"
_MAP = {"cancel_appointment": "cancel", "reschedule_appointment": "reschedule",
        "book_appointment": "book", "lab_result_inquiry": "lab", "goodbye": "goodbye"}
_PRIO = ["cancel", "reschedule", "book", "lab", "goodbye"]   # wie im DialogManager des Prototyps

try:
    sys.path.insert(0, str(_TERMIN))
    import nlu as termin_nlu                                  # archive/termin/nlu.py
    HAVE_TERMIN_NLU = True
except Exception:
    termin_nlu = None
    HAVE_TERMIN_NLU = False
finally:
    if sys.path and sys.path[0] == str(_TERMIN):
        sys.path.pop(0)


def regex_intent(text: str) -> str | None:
    """Regex-NLU des Prototyps auf das gemeinsame Label-Set abgebildet; None = nomatch."""
    if termin_nlu is None:
        return None
    r = termin_nlu.parse(text)
    found = {_MAP[i] for i in r.intents if i in _MAP}
    for p in _PRIO:
        if p in found:
            return p
    if r.affirm:
        return "affirm"
    if r.deny:
        return "deny"
    return None
