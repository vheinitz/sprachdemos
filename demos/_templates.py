"""Mini-Template-DSL im Stil von Chatette/Chatito – erzeugt gelabelte Trainingssätze.

Syntax (bewusst klein gehalten, damit man sie in einer Minute liest):
  {a|b|c}     Alternativen – genau eine wird gewählt
  [text]      optionaler Teil – mit oder ohne
  @slot       Slot – wird durch einen Wert aus SLOTS ersetzt und als Annotation gemerkt
Verschachtelung ist erlaubt: "[{gerne|bitte} ]".

expand(template) liefert ALLE Kombinationen (kartesisches Produkt), sample() zieht
zufällig daraus – so entstehen aus wenigen Zeilen hunderte Sätze. Genau das machen
Chatette/Chatito, nur mit reicherer Syntax (Aliase, Gewichte, Ausgabe im Rasa-Format).
"""
from __future__ import annotations

import itertools
import random
import re

SLOTS = {
    "date": ["am fünfzehnten Dezember", "am 15.12.", "nächsten Montag", "morgen", "übermorgen",
             "am Freitag", "in zwei Wochen", "am 3. Januar"],
    "time": ["um 10 Uhr", "um halb neun", "um 14:30 Uhr", "vormittags", "am Nachmittag"],
}


def _parse(s: str, i: int = 0, stop: str = ""):
    """Rekursiver Abstieg: liefert (Liste von Alternativen-Listen, neue Position).
    Jedes Element ist eine Liste möglicher Fragmente; das Produkt ergibt die Sätze."""
    seq: list[list[list]] = []
    buf = ""
    while i < len(s) and s[i] not in stop:
        c = s[i]
        if c == "{":
            if buf:
                seq.append([[("t", buf)]]); buf = ""
            alts = []
            i += 1
            while True:
                part, i = _parse(s, i, "|}")
                alts.append(part)
                if s[i] == "}":
                    i += 1
                    break
                i += 1
            seq.append([a for alt in alts for a in _flatten(alt)])
        elif c == "[":
            if buf:
                seq.append([[("t", buf)]]); buf = ""
            part, i = _parse(s, i + 1, "]")
            i += 1
            seq.append([[]] + _flatten(part))
        elif c == "@":
            if buf:
                seq.append([[("t", buf)]]); buf = ""
            m = re.match(r"@(\w+)", s[i:])
            seq.append([[("s", m.group(1), v)] for v in SLOTS[m.group(1)]])
            i += len(m.group(0))
        else:
            buf += c
            i += 1
    if buf:
        seq.append([[("t", buf)]])
    return seq, i


def _flatten(seq) -> list[list]:
    """Sequenz von Alternativmengen → Liste aller Fragmentlisten."""
    return [sum(combo, []) for combo in itertools.product(*seq)] if seq else [[]]


def _render(frags) -> tuple[str, dict]:
    text, slots = "", {}
    for f in frags:
        if f[0] == "t":
            text += f[1]
        else:
            slots[f[1]] = f[2]
            text += f[2]
    return re.sub(r"\s+", " ", text).strip(), slots


def expand(template: str) -> list[tuple[str, dict]]:
    seq, _ = _parse(template)
    seen, out = set(), []
    for frags in _flatten(seq):
        t, sl = _render(frags)
        if t not in seen:
            seen.add(t)
            out.append((t, sl))
    return out


def generate(grammar: dict[str, list[str]], per_intent: int = 40, seed: int = 1) -> list[dict]:
    """grammar: intent → Templates. Liefert gelabelte Beispiele {text, intent, slots}."""
    rnd = random.Random(seed)
    data = []
    for intent, templates in grammar.items():
        pool = [s for t in templates for s in expand(t)]
        rnd.shuffle(pool)
        for text, slots in pool[:per_intent]:
            data.append({"text": text, "intent": intent, "slots": slots})
    return data
