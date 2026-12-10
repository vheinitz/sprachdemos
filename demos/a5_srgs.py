"""SRGS + SISR: Grammatik bestimmt, was erkannt werden darf, Tags liefern die Bedeutung.

Klassische Sprachdialogsysteme (Nuance, VoiceXML-Plattformen) erkennen nicht frei, sondern
gegen eine Grammatik im W3C-Format SRGS (Speech Recognition Grammar Specification). Die
Bedeutung kommt über SISR-Tags (Semantic Interpretation for Speech Recognition), kleine
ECMAScript-Schnipsel wie  out.intent = 'book';  oder  out.date = rules.datum;
Folge: Alles in der Grammatik wird robust erkannt und gleich mit Semantik geliefert –
alles außerhalb wird verworfen (nomatch), auch wenn ein Mensch es sofort verstünde.

Diese Demo wendet die Grammatik auf Text an (im echten System sitzt sie im Erkenner und
beschränkt schon die akustische Suche). Matcher: Backtracking über die Elemente
rule / one-of / item (repeat="0-1") / ruleref / tag; SISR nur als kleine Teilmenge
(Zuweisungen von Literalen und rules.X an out bzw. out.feld).
"""
META = {
    "title": "SRGS-Grammatik mit SISR-Tags",
    "group": 5, "order": 1,
    "summary": "Eine W3C-SRGS-Grammatik (XML, im Code sichtbar) für Anliegen und Datum, mit SISR-Tags für die "
               "Semantik, und ein kleiner Interpreter. Zeigt für Sätze in der Grammatik das Ergebnis-Objekt "
               "(intent, day, month) und dass leicht abweichende Sätze komplett verworfen werden – das ist der "
               "Kern des Unterschieds zu Whisper + Regex.",
    "technik": ["SRGS", "SISR", "VoiceXML", "Grammatik", "nomatch", "IVR", "Nuance"],
    "links": [("W3C SRGS 1.0", "https://www.w3.org/TR/speech-grammar/"),
              ("W3C SISR 1.0", "https://www.w3.org/TR/semantic-interpretation/"),
              ("W3C VoiceXML 2.0", "https://www.w3.org/TR/voicexml20/")],
    "search": ["SRGS grammar example tag-format semantics/1.0", "Nuance grammar IVR"],
    "requires": [],
}

import re
import xml.etree.ElementTree as ET

from common import say

GRAMMAR = """<?xml version="1.0" encoding="UTF-8"?>
<grammar xmlns="http://www.w3.org/2001/06/grammar" version="1.0" xml:lang="de-DE"
         root="anliegen" tag-format="semantics/1.0">

  <rule id="anliegen" scope="public">
    <item repeat="0-1">
      <one-of> <item>ich möchte</item> <item>ich will</item> <item>ich würde gern</item> </one-of>
    </item>
    <one-of>
      <item> einen termin <one-of><item>vereinbaren</item><item>machen</item></one-of>
             <tag>out.intent = 'book';</tag> </item>
      <item> meinen termin absagen          <tag>out.intent = 'cancel';</tag> </item>
      <item> meinen termin verschieben      <tag>out.intent = 'reschedule';</tag> </item>
      <item> mein laborergebnis erfahren    <tag>out.intent = 'lab';</tag> </item>
    </one-of>
    <item repeat="0-1"> am <ruleref uri="#datum"/> <tag>out.date = rules.datum;</tag> </item>
  </rule>

  <rule id="datum">
    <ruleref uri="#tag"/> <ruleref uri="#monat"/>
    <tag>out.day = rules.tag; out.month = rules.monat;</tag>
  </rule>

  <rule id="tag">
    <one-of>
      <item>ersten <tag>out = 1;</tag></item>        <item>zweiten <tag>out = 2;</tag></item>
      <item>dritten <tag>out = 3;</tag></item>       <item>zehnten <tag>out = 10;</tag></item>
      <item>zwölften <tag>out = 12;</tag></item>     <item>fünfzehnten <tag>out = 15;</tag></item>
      <item>zwanzigsten <tag>out = 20;</tag></item>  <item>einundzwanzigsten <tag>out = 21;</tag></item>
    </one-of>
  </rule>

  <rule id="monat">
    <one-of>
      <item>januar <tag>out = 1;</tag></item>   <item>februar <tag>out = 2;</tag></item>
      <item>märz <tag>out = 3;</tag></item>     <item>april <tag>out = 4;</tag></item>
      <item>mai <tag>out = 5;</tag></item>      <item>juni <tag>out = 6;</tag></item>
      <item>juli <tag>out = 7;</tag></item>     <item>august <tag>out = 8;</tag></item>
      <item>september <tag>out = 9;</tag></item> <item>oktober <tag>out = 10;</tag></item>
      <item>november <tag>out = 11;</tag></item> <item>dezember <tag>out = 12;</tag></item>
    </one-of>
  </rule>
</grammar>"""

NS = "{http://www.w3.org/2001/06/grammar}"
root = ET.fromstring(GRAMMAR)
RULES = {r.get("id"): r for r in root.findall(NS + "rule")}


def run_tag(script: str, out, rules: dict):
    """SISR-Teilmenge: 'out = X;' und 'out.feld = X;' mit X = Zahl | 'text' | rules.ID"""
    for stmt in filter(None, (s.strip() for s in script.split(";"))):
        m = re.fullmatch(r"out(?:\.(\w+))?\s*=\s*(.+)", stmt)
        lhs, rhs = m.group(1), m.group(2).strip()
        if rhs.startswith("'"):
            val = rhs.strip("'")
        elif rhs.startswith("rules."):
            val = rules[rhs[6:]]
        else:
            val = int(rhs)
        if lhs:
            out = dict(out) if isinstance(out, dict) else {}
            out[lhs] = val
        else:
            out = val
    return out


def seq(nodes, toks, i, out, rules):
    """Folge von Knoten (Text und Elemente) abarbeiten; liefert alle (Position, out, rules)."""
    if not nodes:
        yield i, out, rules
        return
    head, rest = nodes[0], nodes[1:]
    if isinstance(head, str):                           # Wörter müssen exakt passen
        words = head.split()
        if toks[i:i + len(words)] == words:
            yield from seq(rest, toks, i + len(words), out, rules)
        return
    tag = head.tag[len(NS):]
    if tag == "tag":
        yield from seq(rest, toks, i, run_tag(head.text, out, rules), rules)
    elif tag == "ruleref":
        rid = head.get("uri")[1:]
        for j, rout in match_rule(rid, toks, i):
            yield from seq(rest, toks, j, out, {**rules, rid: rout, "latest": rout})
    elif tag == "one-of":
        for alt in head.findall(NS + "item"):
            for j, o, r in seq(children(alt), toks, i, out, rules):
                yield from seq(rest, toks, j, o, r)
    elif tag == "item":
        if head.get("repeat") == "0-1":                 # optional: mit und ohne versuchen
            for j, o, r in seq(children(head), toks, i, out, rules):
                yield from seq(rest, toks, j, o, r)
            yield from seq(rest, toks, i, out, rules)
        else:
            for j, o, r in seq(children(head), toks, i, out, rules):
                yield from seq(rest, toks, j, o, r)


def children(el):
    """Element-Inhalt als Liste aus Textstücken und Kindelementen (Reihenfolge wie im XML)."""
    out = []
    if el.text and el.text.strip():
        out.append(el.text.strip())
    for c in el:
        out.append(c)
        if c.tail and c.tail.strip():
            out.append(c.tail.strip())
    return out


def match_rule(rid, toks, i):
    for j, out, _ in seq(children(RULES[rid]), toks, i, {}, {}):
        # SISR: ohne Zuweisung ist das Ergebnis einer Regel der erkannte Text
        yield j, out if out != {} else " ".join(toks[i:j])


def recognize(sentence: str):
    toks = re.sub(r"[^\wäöüß ]", " ", sentence.lower()).split()
    for j, out in match_rule(root.get("root"), toks, 0):
        if j == len(toks):                              # ganze Äußerung muss passen
            return out
    return None


TESTS = [
    "Ich möchte einen Termin vereinbaren.",
    "Einen Termin machen am fünfzehnten Dezember",
    "Ich will meinen Termin absagen",
    "ich würde gern meinen Termin verschieben am einundzwanzigsten Januar",
    "Mein Laborergebnis erfahren",
    # außerhalb der Grammatik – ein Mensch verstünde alles davon:
    "Ich hätte gern einen Termin",
    "Können Sie meinen Termin bitte absagen?",
    "Ich möchte einen Termin vereinbaren am 15. Dezember",
    "Einen Termin am Freitag",
    "Ähm ich möchte einen Termin vereinbaren",
]

say(f"Grammatik: {len(RULES)} Regeln, root='{root.get('root')}', tag-format={root.get('tag-format')}\n")
for s in TESTS:
    r = recognize(s)
    if r is None:
        say(f"  NOMATCH   {s}")
    else:
        say(f"  MATCH     {s}\n            → {r}")
say("""
Beobachtung: „Ich hätte gern“, „bitte“, Ziffern („15.“), Wochentage und Füllwörter („Ähm“)
stehen nicht in der Grammatik → komplett verworfen. In einer IVR würde der Erkenner
außerdem schon akustisch nur Grammatik-Sätze zulassen und einen ähnlich klingenden
Satz daraus machen. Whisper + Regex (Prototyp) ist toleranter, reicht aber ASR-Fehler
an die NLU weiter. Zwischenform: Vosk mit Phrasenliste (Demo „Vosk: frei vs. Phrasenliste“).""")
