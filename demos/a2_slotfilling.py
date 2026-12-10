"""Form/Slot-Filling: der nächste Schritt wird aus fehlenden Slots berechnet, nicht gezeichnet.

Prinzip wie bei Rasa Forms (oder VoiceXML <form> mit Form Interpretation Algorithm):
  * Ein Formular = Liste von Slots mit Frage und Extraktor.
  * Jeder Satz wird auf ALLE Slots geprüft – wer mehr sagt als gefragt, füllt mehrere auf
    einmal (mixed initiative gratis), Korrekturen („nein, lieber Mittwoch“) überschreiben.
  * Politik: Frage nach dem ersten fehlenden Pflicht-Slot. Sind alle gefüllt → Bestätigung.
Es gibt keine Kantenliste. Ein neuer Slot = eine Zeile in FORMS, kein neuer Zustand.
Bedienung: Beispielgespräch läuft automatisch, danach eigene Sätze über die stdin-Zeile.
"""
META = {
    "title": "Form/Slot-Filling",
    "group": 2, "order": 4,
    "summary": "Dialog als Formular: Slots mit Frage und Extraktor, die nächste Frage ergibt sich aus dem ersten "
               "fehlenden Slot. Mehrere Angaben in einem Satz und Korrekturen funktionieren ohne eine einzige "
               "gezeichnete Kante. Beispielgespräche, danach eigene Eingaben über die stdin-Zeile.",
    "technik": ["Slot-Filling", "Form", "Rasa Forms", "VoiceXML form", "FIA", "frame-based dialogue"],
    "links": [("Rasa Docs (Forms)", "https://rasa.com/docs/"),
              ("W3C VoiceXML 2.0 (Anhang C: Form Interpretation Algorithm)", "https://www.w3.org/TR/voicexml20/")],
    "search": ["Rasa forms slot filling", "frame-based dialogue manager"],
    "requires": [],
}

import re
import sys

import _nlu
from common import say


def ex_name(t, n):
    m = re.search(r"(?:mein name ist|ich heiße|hier ist|hier spricht)\s+([a-zäöüß]+(?:\s+[a-zäöüß]+)?)", t.lower())
    return m.group(1).title() if m else None


def ex_reason(t, n):
    m = re.search(r"\b(vorsorge|impfung|kontrolle|blutabnahme|rezept|schmerz\w*|fieber|husten)\b", t.lower())
    return m.group(1).capitalize() if m else None


FORMS = {
    "book_appointment": [
        ("patient", "Wie ist Ihr Name?", ex_name),
        ("reason", "Worum geht es – Vorsorge, Impfung, Kontrolle oder Beschwerden?", ex_reason),
        ("date", "An welchem Tag möchten Sie kommen?", lambda t, n: n.date),
        ("time", "Um welche Uhrzeit?", lambda t, n: n.time),
    ],
    "cancel_appointment": [
        ("patient", "Wie ist Ihr Name?", ex_name),
        ("date", "Welchen Termin möchten Sie absagen? Nennen Sie das Datum.", lambda t, n: n.date),
    ],
}


class FormPolicy:
    def __init__(self):
        self.form = None
        self.slots: dict = {}
        self.confirming = False

    def next_prompt(self) -> str:
        missing = [(s, q) for s, q, _ in FORMS[self.form] if self.slots.get(s) is None]
        if missing:
            self.confirming = False
            return missing[0][1]                       # ← das ist die ganze „Dialoglogik“
        self.confirming = True
        vals = ", ".join(f"{k}={_nlu.show_date(v) if k == 'date' else v}" for k, v in self.slots.items())
        return f"Ich fasse zusammen: {vals}. Ist das richtig?"

    def handle(self, text: str) -> str:
        n = _nlu.parse(text, fixed=True)
        # Priorität cancel > book: „Ich möchte meinen Termin absagen“ passt auf beide Regeln
        intent = next((i for i in ("cancel_appointment", "book_appointment") if i in n.intents), None)
        if self.form is None and not intent:
            return "Möchten Sie einen Termin vereinbaren oder absagen?"
        if intent and intent != self.form:
            if self.form:                              # Formularwechsel: gemeinsame Slots behalten
                keep = {s for s, _, _ in FORMS[intent]}
                self.slots = {k: v for k, v in self.slots.items() if k in keep}
            self.form = intent
            say(f"   [Formular: {intent}]")
        filled = []
        for slot, _, extract in FORMS[self.form]:      # jeden Satz auf ALLE Slots prüfen
            v = extract(text, n)
            if v is not None and v != self.slots.get(slot):
                self.slots[slot] = v
                filled.append(slot)
        if filled:
            say(f"   [gefüllt: {filled}]")
        if self.confirming and not filled:
            if n.affirm:
                done, self.form, self.slots, self.confirming = self.form, None, {}, False
                return f"Erledigt ({done}). Kann ich sonst noch etwas tun?"
            if n.deny:
                return "Was soll ich ändern? Sagen Sie einfach den neuen Wert."
        return self.next_prompt()


def turn(p: FormPolicy, text: str):
    say(f"Anrufer: {text}")
    reply = p.handle(text)
    say("   Slots: {" + ", ".join(f"{k}: {_nlu.show_date(v) if k == 'date' else v}" for k, v in p.slots.items()) + "}")
    say(f"Assistent: {reply}")


p = FormPolicy()
say("=== Gespräch 1: Schritt für Schritt, mit Korrektur ===")
for t in ["Ich möchte einen Termin", "Mein Name ist Max Mustermann", "Zur Kontrolle", "am Freitag", "um 9 Uhr",
          "Nein, lieber am Mittwoch", "ja"]:
    turn(p, t)
say("\n=== Gespräch 2: alles in einem Satz (mixed initiative ohne Sonderfall) ===")
p = FormPolicy()
for t in ["Hier ist Erika Musterfrau, ich brauche einen Termin zur Impfung am 15. Dezember um 10 Uhr", "ja"]:
    turn(p, t)
say("\n=== Gespräch 3: Wechsel des Anliegens, Name bleibt erhalten ===")
p = FormPolicy()
for t in ["Ich möchte einen Termin, ich heiße Otto Normal", "ach nein, ich möchte meinen Termin absagen",
          "den 21.12.", "ja"]:
    turn(p, t)

say("\n--- Jetzt selbst (leere Zeile oder EOF beendet) ---")
p = FormPolicy()
say("Assistent: Was kann ich für Sie tun?")
for line in sys.stdin:
    if not line.strip():
        break
    turn(p, line.strip())
