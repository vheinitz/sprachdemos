"""Hybrid-Dialog: Modell erkennt den Intent, Regex das Datum, die FSM bleibt das Gerüst.

Die Arbeitsteilung aus der Wissenskarte (Ast 2 „Hybrid“, Ast 3 „Grundsatz“):
  * Intent  – gelerntes Modell (TF-IDF + LogReg, optional Embedding mit --embedding):
              versteht Umformulierungen, die keine Regex vorsieht.
  * Slots   – Regex des Prototyps (archive/termin/nlu.py): Datum/Uhrzeit sind regelhaft,
              Regex ist dort genauer und erklärbar; ein Modell würde Daten erfinden.
  * Dialog  – endlicher Automat mit expliziten Kanten (EDGES) und assert je Übergang:
              Bestätigung und Speichern bleiben deterministisch und testbar.
  * Kontext – der Zustand bestimmt, welche Intents überhaupt sinnvoll sind (Intent-Maske):
              Am Gesprächsanfang ist „nein“ keine Antwort, also zählt dort nur, welches
              Anliegen am wahrscheinlichsten ist. „Ich schaffe es Dienstag nicht“ wird so
              cancel statt deny.
  * Konfidenz – unter einer Schwelle fragt die FSM nach („Möchten Sie einen Termin
              absagen?“) statt zu raten (Ast 7: Bestätigungsstrategie nach Konfidenz).
  * Fakten  – Datum prüft der Code (Sonntag geschlossen, Vergangenheit), nicht das Modell.

Erst läuft ein Beispielgespräch, danach kann man über die Eingabezeile selbst sprechen.
"""
META = {
    "title": "Hybrid: Modell-Intent + Regex-Datum + FSM",
    "group": "K", "order": 12,
    "summary": "Kleiner Termin-Dialog nach dem Hybrid-Prinzip: TF-IDF-Modell bestimmt den Intent "
               "(mit Konfidenz), die Regex-Grammatik des Prototyps liest Datum und Uhrzeit, eine FSM mit "
               "expliziten Kanten führt durch Rückfrage, Bestätigung und Speichern. Bei niedriger "
               "Konfidenz fragt der Dialog nach. Erst ein Beispielgespräch, dann eigene Sätze über "
               "die Eingabezeile. Option --embedding nutzt ein Embedding-Modell als Intent-Erkenner.",
    "combines": ["TF-IDF-Intent-Modell", "Regex-Slots (termin/nlu.py)", "FSM-Dialogmanager",
                 "Konfidenz-Bestätigung"],
    "technik": ["hybrid NLU", "intent classification", "slot filling", "finite state machine",
                "confidence threshold", "clarification question"],
    "links": [("Rasa: Forms (Slot-Filling im Dialog)", "https://rasa.com/docs/"),
              ("pytransitions (Python-FSM)", "https://github.com/pytransitions/transitions")],
    "search": ["hybrid dialogue system rule-based ML", "clarification question low confidence intent"],
    "requires": ["sklearn"],
}

import sys
from datetime import date

import common  # noqa: F401
from common import say
import _nlu_data as D
import _nlu_models as M

TODAY = date(2026, 12, 8)
THRESHOLD = 0.5          # darunter: nachfragen statt raten

if not D.HAVE_TERMIN_NLU:
    say("archive/termin/nlu.py nicht gefunden – die Demo braucht die Regex-Grammatik des Prototyps.")
    sys.exit(2)
nlu = D.termin_nlu

say("Trainiere Intent-Modell …")
model = (M.EmbeddingNLU() if "--embedding" in sys.argv else M.TfidfNLU()).fit(*D.xy(D.TRAIN))
say(f"  {model.name}\n")

STATES = ["GET_INTENT", "CLARIFY", "ASK_DATE", "CONFIRM", "ANYTHING_ELSE", "END"]
EDGES = {
    ("GET_INTENT", "CLARIFY"), ("GET_INTENT", "ASK_DATE"), ("GET_INTENT", "CONFIRM"),
    ("GET_INTENT", "ANYTHING_ELSE"), ("GET_INTENT", "END"),
    ("CLARIFY", "ASK_DATE"), ("CLARIFY", "CONFIRM"), ("CLARIFY", "GET_INTENT"), ("CLARIFY", "ANYTHING_ELSE"),
    ("ASK_DATE", "CONFIRM"), ("ASK_DATE", "ASK_DATE"), ("ASK_DATE", "END"),
    ("CONFIRM", "ANYTHING_ELSE"), ("CONFIRM", "ASK_DATE"), ("CONFIRM", "CONFIRM"),
    ("GET_INTENT", "GET_INTENT"),
    ("ANYTHING_ELSE", "GET_INTENT"), ("ANYTHING_ELSE", "CLARIFY"), ("ANYTHING_ELSE", "ASK_DATE"),
    ("ANYTHING_ELSE", "CONFIRM"), ("ANYTHING_ELSE", "END"),
}
ACTION = {"book": "einen Termin vereinbaren", "reschedule": "einen Termin verschieben",
          "cancel": "einen Termin absagen", "lab": "Ihr Laborergebnis erfahren"}


class Dialog:
    def __init__(self):
        self.state = "GET_INTENT"
        self.intent = None
        self.date = None
        self.time = None
        self.booked: list[str] = []
        self.pending = None

    def go(self, new):
        # Jede Kante muss vorher gezeichnet sein – unerwartete Sprünge fallen im Test sofort auf
        assert (self.state, new) in EDGES, f"Kante {self.state} -> {new} nicht erlaubt"
        self.state = new

    # Intent-Maske je Zustand: welche Intents an dieser Stelle eine sinnvolle Antwort sind
    MASK = {"GET_INTENT": ["book", "reschedule", "cancel", "lab", "goodbye"],
            "ANYTHING_ELSE": ["book", "reschedule", "cancel", "lab", "goodbye", "affirm", "deny"]}

    def understand(self, text):
        p = model.proba(text)
        raw = max(p, key=p.get)
        allowed = self.MASK.get(self.state)
        if allowed:                           # Wahrscheinlichkeiten auf erlaubte Intents renormieren
            p = {k: v for k, v in p.items() if k in allowed}
            z = sum(p.values())
            p = {k: v / z for k, v in p.items()}
        intent = max(p, key=p.get)
        conf = p[intent]
        r = nlu.parse(text, TODAY)            # Regex: Datum, Uhrzeit, Ja/Nein
        masked = f" (ungemasked: {raw})" if raw != intent else ""
        say(f"      [NLU] Modell: {intent} ({conf:.2f}){masked} · Regex: date={r.date} time={r.time}"
            f"{' affirm' if r.affirm else ''}{' deny' if r.deny else ''}")
        return intent, conf, r

    def check_date(self):
        """Fakten prüft der Code: liefert eine Fehlermeldung oder None."""
        if self.date < TODAY:
            return f"{nlu.say_date(self.date)} liegt in der Vergangenheit. Bitte nennen Sie ein anderes Datum."
        if self.date.weekday() == 6 and self.intent != "cancel":
            return "Sonntags ist die Praxis geschlossen. Bitte nennen Sie einen anderen Tag."
        return None

    def start_task(self, intent, r):
        self.intent = intent
        if intent == "lab":
            self.go("ANYTHING_ELSE")
            return "Es liegen noch keine Laborergebnisse vor. Kann ich sonst noch etwas für Sie tun?"
        if r.date:                             # mixed initiative: Datum gleich mitgesagt
            return self.take_date(r)
        self.go("ASK_DATE")
        return {"book": "Für welches Datum?", "reschedule": "Auf welches Datum möchten Sie verschieben?",
                "cancel": "Welchen Termin möchten Sie absagen? Nennen Sie das Datum."}[intent]

    def take_date(self, r):
        self.date, self.time = r.date, r.time
        err = self.check_date()
        if err:
            self.go("ASK_DATE")
            return err
        self.go("CONFIRM")
        return self.confirm_prompt()

    def confirm_prompt(self):
        d = nlu.say_date(self.date, self.time)
        return {"book": f"Ich trage Ihnen {d} ein.", "reschedule": f"Ich verschiebe Ihren Termin auf {d}.",
                "cancel": f"Ich sage Ihren Termin am {d} ab."}[self.intent] + " Ist das richtig?"

    def handle(self, text):
        intent, conf, r = self.understand(text)
        s = self.state
        if s in ("GET_INTENT", "ANYTHING_ELSE"):
            if intent == "goodbye" or (s == "ANYTHING_ELSE" and intent == "deny"):
                self.go("END")
                return "Vielen Dank für Ihren Anruf. Auf Wiederhören!"
            if s == "ANYTHING_ELSE" and intent == "affirm":
                self.go("GET_INTENT")
                return "Was kann ich für Sie tun?"
            if intent in ACTION and conf < THRESHOLD:
                self.intent = intent
                self.pending = r                 # Datum aus dieser Äußerung für nach der Rückfrage merken
                self.go("CLARIFY")
                return f"Habe ich richtig verstanden: Sie möchten {ACTION[intent]}?"
            if intent in ACTION:
                return self.start_task(intent, r)
            return "Sie können einen Termin vereinbaren, verschieben, absagen oder nach Laborergebnissen fragen."
        if s == "CLARIFY":
            if r.affirm and not r.deny:
                return self.start_task(self.intent, r if r.date else self.pending)
            self.go("GET_INTENT")
            return "Entschuldigung. Was möchten Sie tun?"
        if s == "ASK_DATE":
            if intent == "goodbye":
                self.go("END")
                return "Auf Wiederhören!"
            if not r.date:
                self.go("ASK_DATE")
                return "Das Datum habe ich nicht verstanden. Bitte nennen Sie Tag und Monat."
            return self.take_date(r)
        if s == "CONFIRM":
            if r.date and r.date != self.date:  # „Nein, lieber am Mittwoch“
                return self.take_date(r)
            if r.affirm and not r.deny or intent == "affirm":
                self.booked.append(f"{self.intent}: {nlu.show_date(self.date, self.time)}")
                self.go("ANYTHING_ELSE")
                return "Erledigt. Kann ich sonst noch etwas für Sie tun?"
            self.go("ASK_DATE")
            return "Welches Datum stattdessen?"
        return ""


def talk(d, text):
    say(f"Anrufer:    {text}")
    old = d.state
    answer = d.handle(text)
    say(f"Assistent:  {answer}")
    say(f"      [FSM] {old} -> {d.state}\n")


d = Dialog()
say("Assistent:  Guten Tag, Praxis-Assistent. Was kann ich für Sie tun?\n")
for line in ["Ich schaffe es am Dienstag leider nicht",   # keine Regex-Regel – das Modell erkennt cancel
             "Ja, genau",
             "Ja",
             "Ich bräuchte mal einen Dermin",              # Whisper-Fehler – Zeichen-n-Gramme helfen
             "am 20.12.",                                  # Sonntag – der Code lehnt ab, nicht das Modell
             "nächsten Freitag um 9 Uhr",
             "Nein, lieber am Montag",
             "Ja",
             "Nö danke, sonst nichts mehr"]:
    talk(d, line)
say("Gespeichert: " + "; ".join(d.booked))
say(f"Konfidenz-Schwelle {THRESHOLD}: darunter fragt der Dialog nach (Zustand CLARIFY). "
    "„ungemasked“ zeigt, was das Modell ohne Zustandswissen gewählt hätte.\n")

say("Jetzt selbst: Sätze über die Eingabezeile senden (leer oder „ende“ beendet).")
d = Dialog()
say("Assistent:  Was kann ich für Sie tun?")
for line in sys.stdin:
    line = line.strip()
    if not line or line.lower() == "ende":
        break
    talk(d, line)
    if d.state == "END":
        d = Dialog()
        say("(neues Gespräch)\nAssistent:  Was kann ich für Sie tun?")
