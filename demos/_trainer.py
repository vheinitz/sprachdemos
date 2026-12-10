"""Gemeinsame Bausteine der Sprechtrainer-Demos: Fragenkatalog, Bewertung, Lob.

Der Katalog folgt dem Entwurf in wissenskarte/sprechtrainer-plan.md (Abschnitt 4):
Stufe 1 = ein Wort eingeübt, 2 = zwei Wörter, 3 = kurzer Satz halb frei, 4 = frei.
Bewertung bewusst tolerant: Whisper erkennt Einzelwörter schlecht („Oma“ → „Uma“), deshalb
unscharfer Vergleich (difflib-Ähnlichkeit) gegen erwartete Wörter, und bei Stufe 3–4 zählt
nur, DASS geantwortet wurde (Wortzahl), nicht der Inhalt. Nie „falsch“ sagen.
"""
from __future__ import annotations

import difflib
import json
import random
import re

import common

CATALOG_FILE = common.DATA / "fragen.json"

DEFAULT_CATALOG = [
    {"id": "oma", "stufe": 1, "frage": "Wie nennst du die Mama von Mama?", "erwartet": ["Oma"],
     "anlaut": "Es fängt mit O an.", "auswahl": ["Oma", "Opa"], "modell": "Oma. Sag mal: Oma."},
    {"id": "tier", "stufe": 1, "frage": "Welches Tier sagt Wau?", "erwartet": ["Hund"],
     "anlaut": "Es fängt mit H an.", "auswahl": ["Hund", "Katze"], "modell": "Ein Hund. Sag mal: Hund."},
    {"id": "farbe", "stufe": 1, "frage": "Welche Farbe hat eine Banane?", "erwartet": ["gelb"],
     "anlaut": "Es fängt mit G an.", "auswahl": ["gelb", "blau"], "modell": "Gelb. Sag mal: gelb."},
    {"id": "essen", "stufe": 2, "frage": "Was hast du heute gegessen?", "erwartet": ["*"], "min_woerter": 2,
     "anlaut": "Vielleicht Nudeln? Oder Brot?", "auswahl": ["Nudeln", "Brot"],
     "modell": "Zum Beispiel: Nudeln, lecker."},
    {"id": "gesehen", "stufe": 3, "frage": "Wen hast du heute gesehen?", "erwartet": ["*"], "min_woerter": 3,
     "anlaut": "Vielleicht jemanden aus der Klasse?", "auswahl": ["Lena", "Oma"],
     "modell": "Zum Beispiel: Ich habe Lena gesehen."},
    {"id": "schoen", "stufe": 4, "frage": "Was war heute schön?", "erwartet": ["*"], "min_woerter": 3,
     "anlaut": "Denk mal an die Pause.", "auswahl": ["Spielen", "Malen"],
     "modell": "Zum Beispiel: Heute war das Spielen schön."},
]

PRAISE = ["Super!", "Toll gesagt!", "Klasse!", "Prima!", "Das hast du gut gesagt!"]
GENTLE = ["Danke dir!", "Schön, dass du etwas gesagt hast!", "Gut gemacht, dass du geantwortet hast!"]
# Negatives kurz anerkennen und überleiten, nicht verbieten (Wissenskarte Ast 9)
NEGATIVE = re.compile(r"\b(doof|blöd|bloed|traurig|nicht schön|schlecht|gestritten|geärgert|ärger|weh)\w*")


def load_catalog() -> list[dict]:
    """data/fragen.json, beim ersten Mal aus DEFAULT_CATALOG angelegt – zum Selbstbearbeiten."""
    if not CATALOG_FILE.exists():
        CATALOG_FILE.write_text(json.dumps(DEFAULT_CATALOG, ensure_ascii=False, indent=2), encoding="utf-8")
    return json.loads(CATALOG_FILE.read_text(encoding="utf-8"))


def norm(s: str) -> list[str]:
    return re.findall(r"[a-zäöüß]+", s.lower())


def evaluate(item: dict, text: str) -> dict:
    """→ {'ok': bool, 'match': Wort|None, 'score': 0..1, 'negativ': bool, 'woerter': n}"""
    words = norm(text)
    res = {"ok": False, "match": None, "score": 0.0, "negativ": bool(NEGATIVE.search(text.lower())),
           "woerter": len(words)}
    if item["erwartet"] == ["*"]:
        res["ok"] = len(words) >= item.get("min_woerter", 1)
        res["score"] = min(1.0, len(words) / max(1, item.get("min_woerter", 1)))
        return res
    for exp in item["erwartet"]:
        for w in words:
            r = difflib.SequenceMatcher(a=exp.lower(), b=w).ratio()
            if r > res["score"]:
                res.update(score=r, match=w)
    res["ok"] = res["score"] >= 0.6          # „Uma“ ↔ „Oma“ = 0,67 zählt noch
    return res


def feedback(item: dict, ev: dict) -> str:
    if ev["negativ"]:
        return "Ja, das war unangenehm. Und was war heute ein bisschen schön?"
    if ev["ok"]:
        if item["erwartet"] != ["*"]:
            return f"{random.choice(PRAISE)} {item['erwartet'][0]}!"
        return random.choice(PRAISE)
    return random.choice(GENTLE)              # nie „falsch“ – Antworten an sich ist der Erfolg


def whisper_prompt(item: dict) -> str:
    """initial_prompt mit den erwarteten Wörtern: hilft Whisper bei Einzelwörtern."""
    exp = [e for e in item["erwartet"] if e != "*"] + item.get("auswahl", [])
    return "Ein Kind antwortet kurz. " + ", ".join(exp) + "."
