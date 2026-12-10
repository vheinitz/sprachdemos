"""Regelbasiertes NLU: Intent-Erkennung und Slot-Extraktion per Grammatik (Regex).

Begriffe wie in Sprachdialogsystemen üblich (W3C SRGS/SISR, VoiceXML):
  * Intent – das Anliegen einer Äußerung (book_appointment, affirm, ...)
  * Slot   – ein Wert, den der Dialog braucht (date, time, patient)

Eingabe ist ASR-Text von Whisper: Zahlen kommen meist als Ziffern ("12. Dezember"),
gelegentlich ausgeschrieben ("zwölften Dezember") – beides wird verstanden.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

# ------------------------------------------------------------------ Intents
# Reihenfolge zählt nur für die Lesbarkeit; alle passenden Intents werden gesammelt,
# der Dialogmanager entscheidet die Priorität (cancel > reschedule > book > lab).
INTENT_GRAMMAR = [
    # "löschen" wird verstanden, gespeichert wird aber eine Absage (status=cancelled)
    ("cancel_appointment",
     r"\b(absag|abzusag|stornier|lösch|loesch|streich|annullier|cancel)\w*"
     r"|termin\w*\b.*\bnicht (wahrnehm|kommen)|\b(kann|werde) (den|meinen) termin nicht"
     r"|\bsag\w*\b.*\bab\b"),                     # trennbares Verb: "sagen Sie ihn ab"
    ("reschedule_appointment",
     r"termin\w*\b.*\b(änder|aender|verschieb|verleg|umleg|umbuch|tausch)"
     r"|(änder|aender|verschieb|verleg|umleg|umbuch)\w*\b.*\btermin"
     r"|\b(verschieb|verleg|umbuch)\w*"),          # "lieber verschieben" ohne "Termin"
    ("book_appointment",
     r"termin\w*\b.*\b(vereinbar|mach|buch|ausmach|hab|bekomm|reservier|eintrag|brauch|geben)"
     r"|(vereinbar|buch|reservier|ausmach)\w*\b.*\btermin"
     r"|\b(neue[nm]?|einen)\s+termin"
     r"|\bnoch (einen|ein|nen)\b"),                 # "ja, noch einen am 17." auf "sonst noch etwas?"
    ("lab_result_inquiry",
     r"labor|befund|blutwert|blutbild|testergebnis|untersuchungsergebnis|\bergebnis"),
    ("goodbye",
     r"tschüss|tschüs|auf wiederseh|auf wiederhör|wiederhören|wiedersehen|"
     r"das war(\s+e?s)?(\s+alles)?\b|das wär'?s|das wäre alles|nichts (mehr|weiter)|\bende\b|auflegen"),
]

AFFIRM = r"\b(ja|jawohl|jo|genau|richtig|korrekt|stimmt|gerne?|okay|ok|passt|einverstanden|bitte|sicher|natürlich)\b"
DENY = r"\b(nein|nee|ne|nö|nicht|falsch|keine?n?|danke,? das war)\b"


@dataclass
class NLUResult:
    text: str
    intents: set = field(default_factory=set)
    affirm: bool = False
    deny: bool = False
    date: date | None = None
    time: str | None = None          # "HH:MM"
    date_text: str | None = None     # erkannte Textstelle (Debug)

    def __str__(self):
        parts = [f"intents={sorted(self.intents) or '-'}"]
        if self.affirm: parts.append("affirm")
        if self.deny: parts.append("deny")
        if self.date: parts.append(f"date={self.date.isoformat()}")
        if self.time: parts.append(f"time={self.time}")
        return " ".join(parts)


def normalize(text: str) -> str:
    t = text.lower()
    t = re.sub(r"[„“\"!?;]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def parse(text: str, today: date | None = None) -> NLUResult:
    today = today or date.today()
    t = normalize(text)
    r = NLUResult(text=text)
    for name, pattern in INTENT_GRAMMAR:
        if re.search(pattern, t):
            r.intents.add(name)
    # Ja/Nein: "nein danke" ist Verneinung, "ja bitte" Zustimmung.
    # Bei beidem ("ja, nein, doch nicht") gilt das zuletzt Gesagte.
    a = [m.start() for m in re.finditer(AFFIRM, t)]
    d = [m.start() for m in re.finditer(DENY, t)]
    if a and d:
        r.affirm, r.deny = (a[-1] > d[-1]), (d[-1] > a[-1])
    else:
        r.affirm, r.deny = bool(a), bool(d)
    r.date, r.date_text = parse_date(t, today)
    r.time = parse_time(t)
    return r


# ------------------------------------------------------------------ Zahlwörter
_UNITS = ["", "ein", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"]
_ORD_UNITS = {"ers": 1, "zwei": 2, "drit": 3, "vier": 4, "fünf": 5, "sechs": 6, "sieb": 7,
              "sieben": 7, "ach": 8, "neun": 9}
_TEENS = {"zehn": 10, "elf": 11, "zwölf": 12, "dreizehn": 13, "vierzehn": 14, "fünfzehn": 15,
          "sechzehn": 16, "siebzehn": 17, "achtzehn": 18, "neunzehn": 19}


def _word_to_day(w: str) -> int | None:
    """'zwölften' → 12, 'einundzwanzigsten' → 21, 'erste' → 1."""
    w = re.sub(r"(ten|te|ter|tem|tes|sten|ste|ster|stem)$", "", w)
    if w in _ORD_UNITS:
        return _ORD_UNITS[w]
    if w in _TEENS:
        return _TEENS[w]
    if w in ("zwanzig", "dreißig", "dreissig"):
        return 20 if w == "zwanzig" else 30
    m = re.fullmatch(r"(\w+?)und(zwanzig|dreißig|dreissig)", w)
    if m and m.group(1) in _UNITS:
        return _UNITS.index(m.group(1)) + (20 if m.group(2) == "zwanzig" else 30)
    return None


_DAY_WORD = (r"(?:(?:ein|zwei|drei|vier|fünf|sechs|sieben|acht|neun)und(?:zwanzig|dreißig|dreissig)s?"
             r"|zwanzigs?|dreißigs?|dreissigs?|dreizehn|vierzehn|fünfzehn|sechzehn|siebzehn|achtzehn"
             r"|neunzehn|zehn|elf|zwölf|ers|zwei|drit|vier|fünf|sechs|sieb(?:en)?|ach|neun)"
             r"(?:ten|te|ter|tem|tes)")

MONTHS = {"januar": 1, "jänner": 1, "jan": 1, "februar": 2, "feb": 2, "märz": 3, "maerz": 3,
          "april": 4, "apr": 4, "mai": 5, "juni": 6, "jun": 6, "juli": 7, "jul": 7, "august": 8,
          "aug": 8, "september": 9, "sep": 9, "sept": 9, "oktober": 10, "okt": 10,
          "november": 11, "nov": 11, "dezember": 12, "dez": 12}
_MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))

WEEKDAYS = ["montag", "dienstag", "mittwoch", "donnerstag", "freitag", "samstag", "sonntag"]


def _future(y: int | None, m: int, d: int, today: date) -> date | None:
    """Ohne Jahr: nächstes Vorkommen ab heute."""
    try:
        if y is not None:
            return date(y if y > 100 else 2000 + y, m, d)
        cand = date(today.year, m, d)
        return cand if cand >= today else date(today.year + 1, m, d)
    except ValueError:
        return None


def parse_date(t: str, today: date) -> tuple[date | None, str | None]:
    # 12.12.2026 / 12.12. / 12.12 (nicht als Uhrzeit "12:30")
    m = re.search(r"\b(\d{1,2})\.\s?(\d{1,2})\.(?:\s?(\d{2,4}))?(?!\d)", t)
    if m:
        y = int(m.group(3)) if m.group(3) else None
        return _future(y, int(m.group(2)), int(m.group(1)), today), m.group(0)
    # 12. Dezember (2026) / 12 Dezember / zwölften Dezember
    m = re.search(rf"\b(\d{{1,2}})\.?\s*({_MONTH_RE})\.?\b(?:\s*(\d{{4}}))?", t) \
        or re.search(rf"\b({_DAY_WORD})\s+({_MONTH_RE})\.?\b(?:\s*(\d{{4}}))?", t)
    if m:
        d = int(m.group(1)) if m.group(1).isdigit() else _word_to_day(m.group(1))
        if d:
            y = int(m.group(3)) if m.group(3) else None
            return _future(y, MONTHS[m.group(2)], d, today), m.group(0)
    # nur Tag: "am 16." / "den sechzehnten" → nächstes Vorkommen (dieser oder nächster Monat)
    m = re.search(rf"\b(?:am|den|zum)\s+(?:(\d{{1,2}})\.(?!\d)|({_DAY_WORD})\b)", t)
    if m:
        d = int(m.group(1)) if m.group(1) else _word_to_day(m.group(2))
        if d and 1 <= d <= 31:
            y, mo = today.year, today.month
            for _ in range(3):              # Monate ohne diesen Tag (31.) überspringen
                if d >= today.day or (y, mo) != (today.year, today.month):
                    try:
                        return date(y, mo, d), m.group(0)
                    except ValueError:
                        pass
                y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
    # relative Angaben
    if re.search(r"\bübermorgen\b", t):
        return today + timedelta(days=2), "übermorgen"
    if re.search(r"\bmorgen\b", t) and not re.search(r"\bguten morgen\b", t):
        return today + timedelta(days=1), "morgen"
    if re.search(r"\bheute\b", t):
        return today, "heute"
    m = re.search(r"\bin (einer|zwei|drei|vier|\d) wochen?\b", t)
    if m:
        n = {"einer": 1, "zwei": 2, "drei": 3, "vier": 4}.get(m.group(1)) or int(m.group(1))
        return today + timedelta(weeks=n), m.group(0)
    # (nächsten) Montag – immer der nächste kommende, nie heute
    m = re.search(rf"\b(nächste[nmr]?\s+|kommende[nmr]?\s+)?({'|'.join(WEEKDAYS)})\b", t)
    if m:
        delta = (WEEKDAYS.index(m.group(2)) - today.weekday()) % 7 or 7
        return today + timedelta(days=delta), m.group(0)
    return None, None


def parse_time(t: str) -> str | None:
    m = re.search(r"\b(\d{1,2})[:.](\d{2})\s*uhr\b|\b(\d{1,2}):(\d{2})\b", t)
    if m:
        h, mi = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        if int(h) < 24 and int(mi) < 60:
            return f"{int(h):02d}:{int(mi):02d}"
    m = re.search(r"\bum (\d{1,2})(?: uhr)?(?: (\d{1,2}))?\b", t)
    if m and int(m.group(1)) < 24:
        mi = int(m.group(2)) if m.group(2) and int(m.group(2)) < 60 else 0
        return f"{int(m.group(1)):02d}:{mi:02d}"
    return None


# ------------------------------------------------------------------ Name (Slot "patient")
_NAME_PATTERNS = [
    r"(?:mein name ist|ich heiße|ich heisse|hier ist|hier spricht|ich bin|name ist)\s+(.+)",
    r"^(?:ja,?\s*)?(.+)$",   # Rückfallebene: die ganze Antwort ist der Name
]
_NAME_STOP = {"ja", "nein", "hallo", "guten", "tag", "also", "äh", "ähm", "frau", "herr"}
# Wörter, die in keinem Namen vorkommen: dann ist die Antwort kein Name, sondern ein Satz
_NOT_A_NAME = {"ich", "möchte", "will", "würde", "termin", "einen", "bitte", "was", "wie", "wer",
               "sie", "der", "die", "das", "ist", "nicht", "weiß", "kann", "habe", "mein", "meinen",
               "labor", "ergebnis", "warum", "wozu", "brauchen", "sage", "sagen"}


def parse_name(text: str) -> str | None:
    t = re.sub(r"[.,!?]", " ", text).strip()
    for i, p in enumerate(_NAME_PATTERNS):
        m = re.search(p, t, flags=re.IGNORECASE)
        if m:
            if i == len(_NAME_PATTERNS) - 1 and _NOT_A_NAME & set(m.group(1).lower().split()):
                return None
            words = [w for w in m.group(1).split() if w.lower() not in _NAME_STOP]
            words = [w for w in words if re.fullmatch(r"[A-Za-zÄÖÜäöüß\-']+", w)]
            if 1 <= len(words) <= 4:
                return " ".join(w[:1].upper() + w[1:] for w in words)
    return None


# ------------------------------------------------------------------ Ausgabe für TTS
_ORD_WORDS = {1: "ersten", 2: "zweiten", 3: "dritten", 4: "vierten", 5: "fünften", 6: "sechsten",
              7: "siebten", 8: "achten", 9: "neunten", 10: "zehnten", 11: "elften", 12: "zwölften",
              13: "dreizehnten", 14: "vierzehnten", 15: "fünfzehnten", 16: "sechzehnten",
              17: "siebzehnten", 18: "achtzehnten", 19: "neunzehnten", 20: "zwanzigsten",
              30: "dreißigsten"}
_MONTH_NAMES = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August",
                "September", "Oktober", "November", "Dezember"]


def day_ordinal(d: int) -> str:
    if d in _ORD_WORDS:
        return _ORD_WORDS[d]
    tens = "zwanzigsten" if d < 30 else "dreißigsten"
    return f"{_UNITS[d % 10]}und{tens}"


def say_date(d: date, time: str | None = None) -> str:
    """Datum so ausschreiben, dass TTS es korrekt vorliest: 'Freitag, den zwölften Dezember'."""
    s = f"{WEEKDAYS[d.weekday()].capitalize()}, den {day_ordinal(d.day)} {_MONTH_NAMES[d.month - 1]}"
    if d.year != date.today().year:
        s += f" {d.year}"
    if time:
        h, m = time.split(":")
        s += f" um {int(h)} Uhr" + (f" {int(m)}" if int(m) else "")
    return s


def show_date(d: date, time: str | None = None) -> str:
    """Kurzform für die Anzeige: 'Fr 12.12.2026 10:30'."""
    return f"{WEEKDAYS[d.weekday()][:2].capitalize()} {d:%d.%m.%Y}" + (f" {time}" if time else "")
