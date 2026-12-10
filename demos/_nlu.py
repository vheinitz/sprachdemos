"""Kompakte Regex-NLU für die Demos (nach Vorbild archive/termin/nlu.py, stark gekürzt).

Begriffe: Intent = Absicht des Satzes (book_appointment, …), Slot = herausgezogener Wert
(date, time). Dasselbe Modell wie SRGS/SISR in VoiceXML, nur mit Regex statt Grammatik.

parse() protokolliert, welche Regel gegriffen hat (für die Anzeige). Mit fixed=False
bleiben die drei Schwächen aus dem Review des Prototyps absichtlich drin:
  * goodbye-Regel "ende" ohne Wortgrenze  → „Wochenende“ legt auf
  * DENY enthält "nicht"                   → „Ja, ich kann nicht kommen“ wird deny
  * Datum "TT.MM" ohne Kontextprüfung       → „um 10.12 Uhr“ wird 10. Dezember
fixed=True zeigt die jeweilige Korrektur.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

MONTHS = {"januar": 1, "jänner": 1, "februar": 2, "märz": 3, "april": 4, "mai": 5, "juni": 6, "juli": 7,
          "august": 8, "september": 9, "oktober": 10, "november": 11, "dezember": 12}
_ORD = ["ers", "zwei", "drit", "vier", "fünf", "sechs", "sieb", "ach", "neun", "zehn", "elf", "zwölf",
        "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn"]
ORDINALS = {w: i + 1 for i, w in enumerate(_ORD)}
for i, pre in enumerate(["", "einund", "zweiund", "dreiund", "vierund", "fünfund", "sechsund", "siebenund",
                         "achtund", "neunund"]):
    ORDINALS[pre + "zwanzigs"] = 20 + i
ORDINALS["dreißigs"] = 30
ORDINALS["einunddreißigs"] = 31
HOURWORDS = {w: i for i, w in enumerate("null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf "
                                        "dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn".split())}
HOURWORDS["ein"] = 1
WEEKDAYS = ["montag", "dienstag", "mittwoch", "donnerstag", "freitag", "samstag", "sonntag"]
DAYNAMES = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]

# (Intent, Regelname, Regex) – Reihenfolge = Anzeige; die Priorität entscheidet der Dialogmanager
INTENT_RULES = [
    ("cancel_appointment", "absag-Stamm", r"\b(absag|abzusag|stornier|lösch|streich)\w*"),
    ("cancel_appointment", "nicht wahrnehmen", r"termin\w*\b.*\bnicht\b.*\b(wahrnehm|kommen)"),
    ("cancel_appointment", "trennbar: sag…ab", r"\bsag\w*\b.*\bab\b"),      # „sagen Sie ihn ab“
    ("cancel_appointment", "kann…nicht kommen", r"\b(kann|werde)\b.*\bnicht\b.*\b(kommen|wahrnehm)"),
    ("reschedule_appointment", "termin…ändern", r"termin\w*\b.*\b(änder|verschieb|verleg)\w*"),
    ("book_appointment", "termin…vereinbaren", r"termin\w*\b.*\b(vereinbar|mach|buch|hab|brauch|bekomm)\w*"),
    ("book_appointment", "vereinbaren…termin", r"\b(vereinbar|buch|brauch|möchte|hätte)\w*\b.*\btermin"),
    ("book_appointment", "einen termin", r"\b(einen|neuen) termin\b"),
    ("lab_result_inquiry", "labor", r"\b(labor|befund|blutwert|ergebnis)\w*"),
]
GOODBYE_BUGGY = r"tschüss|auf wieder(sehen|hören)|das war'?s|nichts mehr|ende|auflegen"
GOODBYE_FIXED = r"\btschüss\b|\bauf wieder(sehen|hören)\b|\bdas war'?s\b|\bnichts mehr\b|\bende\b|\bauflegen\b"
AFFIRM = r"\b(ja|jawohl|genau|richtig|korrekt|stimmt|gerne?|okay|ok|passt|bitte)\b"
DENY_BUGGY = r"\b(nein|nee|nö|nicht|falsch|kein\w*)\b"
DENY_FIXED = r"^\W*(nein|nee|nö|falsch)\b|\b(nein|nee|nö|falsch)\W*$|^\W*(lieber )?nicht\W*$"


@dataclass
class NLUResult:
    text: str
    intents: set = field(default_factory=set)
    affirm: bool = False
    deny: bool = False
    date: date | None = None
    time: str | None = None
    rules: list = field(default_factory=list)        # (Was, Regelname, gefundener Text)


def _next_occurrence(day: int, month: int, today: date) -> date | None:
    for y in (today.year, today.year + 1):
        try:
            d = date(y, month, day)
        except ValueError:
            continue
        if d >= today:
            return d
    return None


def parse(text: str, today: date | None = None, fixed: bool = False) -> NLUResult:
    today = today or date.today()
    t = re.sub(r"[\"„“!?;,]", " ", text.lower()).strip()
    r = NLUResult(text)

    for intent, name, rx in INTENT_RULES:
        m = re.search(rx, t)
        if m:
            r.intents.add(intent)
            r.rules.append((intent, name, m.group(0)))
    m = re.search(GOODBYE_FIXED if fixed else GOODBYE_BUGGY, t)
    if m:
        r.intents.add("goodbye")
        r.rules.append(("goodbye", "goodbye" + (" (mit \\b)" if fixed else " (ohne \\b!)"), m.group(0)))

    ma = list(re.finditer(AFFIRM, t))
    md = list(re.finditer(DENY_FIXED if fixed else DENY_BUGGY, t))
    # Kommt beides vor, gilt das zuletzt Gesagte („Ja, nein, doch nicht“ → deny)
    if ma and md:
        if ma[-1].start() > md[-1].start():
            ma, md = ma, []
        else:
            ma = []
    if ma:
        r.affirm = True
        r.rules.append(("affirm", "AFFIRM", ma[-1].group(0)))
    if md:
        r.deny = True
        r.rules.append(("deny", "DENY" + ("" if fixed else " (enthält 'nicht'!)"), md[-1].group(0)))

    # Uhrzeit zuerst, damit fixed die Uhrzeit-Stelle beim Datum ausschließen kann
    time_span = None
    m = re.search(r"\bum (\d{1,2})[:.](\d{2})(?: uhr)?|\b(\d{1,2}):(\d{2})\b|\bum (\d{1,2}) uhr(?: (\d{1,2}))?", t)
    if m:
        g = m.groups()
        h, mi = (g[0], g[1]) if g[0] else (g[2], g[3]) if g[2] else (g[4], g[5] or "0")
        if int(h) < 24 and int(mi) < 60:
            r.time = f"{int(h):02d}:{int(mi):02d}"
            r.rules.append(("time", "Uhrzeit", m.group(0)))
            time_span = m.span()

    if not r.time:                           # Whisper schreibt Zahlen meist als Ziffern, aber nicht immer
        m = re.search(r"\bum (" + "|".join(HOURWORDS) + r") uhr\b", t)
        if m:
            r.time = f"{HOURWORDS[m.group(1)]:02d}:00"
            r.rules.append(("time", "Uhrzeit (Zahlwort)", m.group(0)))
            time_span = m.span()

    def free(mt):          # fixed: Datumstreffer innerhalb der Uhrzeit ignorieren
        return not (fixed and time_span and mt.start() < time_span[1] and mt.end() > time_span[0])

    for mt in re.finditer(r"\b(\d{1,2})\.(\d{1,2})\.?(\d{4})?(?!\d)", t):
        if not free(mt):
            continue
        d, mo, y = int(mt.group(1)), int(mt.group(2)), mt.group(3)
        try:
            r.date = date(int(y), mo, d) if y else _next_occurrence(d, mo, today)
        except ValueError:
            continue
        if r.date:
            r.rules.append(("date", "TT.MM(.JJJJ)" + ("" if fixed else " (ohne Kontext!)"), mt.group(0)))
            break
    if not r.date:
        mon = "|".join(MONTHS)
        ordw = "|".join(sorted(ORDINALS, key=len, reverse=True))
        m = re.search(rf"\b(?:(\d{{1,2}})\.?|({ordw})(?:te|ten|ter|tem|tes|ste|sten)?) ({mon})\b", t)
        if m:
            day = int(m.group(1)) if m.group(1) else ORDINALS[m.group(2)]
            r.date = _next_occurrence(day, MONTHS[m.group(3)], today)
            r.rules.append(("date", "Tag + Monatsname", m.group(0)))
    if not r.date:
        m = re.search(r"\b(übermorgen|morgen|heute)\b", t)
        if m and not re.search(r"guten morgen", t):
            r.date = today + timedelta(days={"heute": 0, "morgen": 1, "übermorgen": 2}[m.group(1)])
            r.rules.append(("date", "relativ", m.group(0)))
    if not r.date:
        m = re.search(r"\b(" + "|".join(WEEKDAYS) + r")\b", t)
        if m:
            delta = (WEEKDAYS.index(m.group(1)) - today.weekday() - 1) % 7 + 1     # nie heute
            r.date = today + timedelta(days=delta)
            r.rules.append(("date", "Wochentag", m.group(0)))
    return r


def say_date(d: date, time: str | None = None) -> str:
    """Datum für TTS ausschreiben, statt es Piper zu überlassen („15.12.“ liest Piper schlecht)."""
    ordw = {v: k for k, v in ORDINALS.items()}
    w = ordw[d.day] + "ten"                  # ers+ten, sieb+ten, zwanzigs+ten
    names = list(MONTHS)
    names.remove("jänner")
    s = f"{DAYNAMES[d.weekday()]}, den {w} {names[d.month - 1].capitalize()}"
    if time:
        h, m = time.split(":")
        s += f" um {int(h)} Uhr" + (f" {int(m)}" if int(m) else "")
    return s


def show_date(d: date, time: str | None = None) -> str:
    return f"{DAYNAMES[d.weekday()][:2]} {d:%d.%m.%Y}" + (f" {time}" if time else "")
