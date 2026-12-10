"""Kleiner FSM-Dialogmanager für die Demos (Muster aus archive/termin/dialog.py, gekürzt).

Begriffe:
  * FSM (finite state machine) – endlicher Automat: Zustände + erlaubte Übergänge (EDGES)
  * nomatch – Äußerung passt zu nichts, was im Zustand erwartet wird (VoiceXML-Begriff)
  * mixed initiative – der Anrufer gibt mehr als gefragt („Termin am Freitag“) → Frage überspringen
Der Manager hat kein I/O: handle(text) → Liste von Sätzen. Dadurch ist er ohne Audio testbar.
"""
from __future__ import annotations

from datetime import date

from _nlu import parse, say_date

STATES = {
    "GREETING": "Begrüßung", "GET_INTENT": "Anliegen?", "BOOK_DATE": "Wunschdatum?",
    "BOOK_CONFIRM": "Termin\nbestätigen", "CANCEL_CONFIRM": "Absage\nbestätigen", "LAB_RESULT": "Labor-\nauskunft",
    "ANYTHING_ELSE": "Sonst noch\netwas?", "GOODBYE": "Verab-\nschiedung", "END": "Ende",
}
EDGES = {
    ("GREETING", "GET_INTENT"),
    ("GET_INTENT", "BOOK_DATE"), ("GET_INTENT", "BOOK_CONFIRM"),          # BOOK_CONFIRM = mixed initiative
    ("GET_INTENT", "CANCEL_CONFIRM"), ("GET_INTENT", "LAB_RESULT"), ("GET_INTENT", "ANYTHING_ELSE"),
    ("BOOK_DATE", "BOOK_CONFIRM"), ("BOOK_CONFIRM", "BOOK_DATE"), ("BOOK_CONFIRM", "ANYTHING_ELSE"),
    ("CANCEL_CONFIRM", "ANYTHING_ELSE"), ("LAB_RESULT", "ANYTHING_ELSE"),
    ("ANYTHING_ELSE", "GET_INTENT"), ("ANYTHING_ELSE", "BOOK_DATE"), ("ANYTHING_ELSE", "BOOK_CONFIRM"),
    ("ANYTHING_ELSE", "CANCEL_CONFIRM"), ("ANYTHING_ELSE", "LAB_RESULT"), ("ANYTHING_ELSE", "GOODBYE"),
    ("BOOK_CONFIRM", "BOOK_CONFIRM"),                                       # neues Datum in der Bestätigung
    ("GOODBYE", "END"),
} | {(s, t) for s in ("GET_INTENT", "BOOK_DATE", "BOOK_CONFIRM", "CANCEL_CONFIRM") for t in ("GOODBYE", "END")} | {("ANYTHING_ELSE", "END")}
# (s, "END") = Abbruch nach 3× nomatch; (s, "GOODBYE") = Anrufer verabschiedet sich mittendrin
# Lage im Graphen als Bruchteil der Fläche (x, y)
POS = {"GREETING": (.12, .10), "GET_INTENT": (.40, .10), "BOOK_DATE": (.15, .42), "BOOK_CONFIRM": (.15, .72),
       "CANCEL_CONFIRM": (.45, .50), "LAB_RESULT": (.75, .40), "ANYTHING_ELSE": (.55, .88),
       "GOODBYE": (.85, .72), "END": (.88, .93)}

HELP = "Sie können sagen: Ich möchte einen Termin, ich möchte meinen Termin absagen, oder: Laborergebnis."


class DialogManager:
    def __init__(self, today: date | None = None, fixed_nlu: bool = True):
        self.today = today or date.today()
        self.fixed = fixed_nlu
        self.appointments: list[tuple[date, str | None]] = []
        self.state = "GREETING"
        self.path: list[tuple[str, str]] = []
        self.nomatch = 0
        self.pending: tuple[date, str | None] | None = None
        self.last_nlu = None

    @property
    def ended(self):
        return self.state == "END"

    def _go(self, new: str):
        # Jede Kante muss im Modell stehen – ein Programmierfehler fällt im Test sofort auf
        assert (self.state, new) in EDGES, f"Übergang {self.state} → {new} nicht in EDGES"
        self.path.append((self.state, new))
        if new != self.state:
            self.nomatch = 0
        self.state = new

    def start(self) -> list[str]:
        self.path = []
        self._go("GET_INTENT")
        return ["Guten Tag, hier ist der lokale Assistent der Praxis. Ich kann Termine vereinbaren oder absagen "
                "und Laborergebnisse nennen. Was kann ich für Sie tun?"]

    def handle(self, text: str) -> list[str]:
        self.path = []
        n = self.last_nlu = parse(text, self.today, self.fixed)
        if "goodbye" in n.intents and len(n.intents) == 1 and not n.date:
            return self._bye()
        st = self.state
        if st in ("GET_INTENT", "ANYTHING_ELSE"):
            # Priorität: cancel > book > lab (wie im Prototyp)
            if "cancel_appointment" in n.intents:
                return self._cancel()
            if "book_appointment" in n.intents:
                return self._book(n)
            if "lab_result_inquiry" in n.intents:
                self._go("LAB_RESULT")
                self._go("ANYTHING_ELSE")
                return ["Für Sie liegen noch keine Laborergebnisse vor.", "Kann ich sonst noch etwas tun?"]
            if st == "ANYTHING_ELSE" and n.deny:        # vor dem nomatch: „Nein, danke“ beendet
                return self._bye()
            if st == "ANYTHING_ELSE" and n.affirm:
                self._go("GET_INTENT")
                return ["Was kann ich für Sie tun?"]
            return self._nomatch()
        if st == "BOOK_DATE":
            return self._book(n) if n.date else self._nomatch("Bitte nennen Sie ein Datum, zum Beispiel: am Freitag.")
        if st == "BOOK_CONFIRM":
            if n.date:                                  # „Nein, lieber am Mittwoch“ → neu bestätigen
                return self._book(n)
            if n.affirm:
                self.appointments.append(self.pending)
                self._go("ANYTHING_ELSE")
                return [f"Ihr Termin am {say_date(*self.pending)} ist eingetragen.", "Kann ich sonst noch etwas tun?"]
            if n.deny:
                self._go("BOOK_DATE")
                return ["Welches Datum möchten Sie stattdessen?"]
            return self._nomatch("Bitte antworten Sie mit ja oder nein.")
        if st == "CANCEL_CONFIRM":
            if n.affirm or n.deny:
                d = self.appointments[-1]
                if n.affirm:
                    self.appointments.pop()
                self._go("ANYTHING_ELSE")
                msg = f"Ihr Termin am {say_date(*d)} ist abgesagt." if n.affirm else "Gut, der Termin bleibt."
                return [msg, "Kann ich sonst noch etwas tun?"]
            return self._nomatch("Bitte antworten Sie mit ja oder nein.")
        return []

    def _book(self, n) -> list[str]:
        if not n.date:
            self._go("BOOK_DATE")
            return ["Gerne. An welchem Tag möchten Sie kommen?"]
        if n.date < self.today:
            if self.state != "BOOK_DATE":
                self._go("BOOK_DATE")
            return ["Das Datum liegt in der Vergangenheit. Bitte nennen Sie ein anderes."]
        if n.date.weekday() == 6:
            if self.state != "BOOK_DATE":
                self._go("BOOK_DATE")
            return ["Sonntags ist die Praxis geschlossen. Bitte nennen Sie einen anderen Tag."]
        self.pending = (n.date, n.time)
        self._go("BOOK_CONFIRM")
        return [f"Ich wiederhole: {say_date(n.date, n.time)}. Ist das richtig?"]

    def _cancel(self) -> list[str]:
        if not self.appointments:
            self._go("ANYTHING_ELSE")
            return ["Für Sie ist derzeit kein Termin eingetragen.", "Kann ich sonst noch etwas tun?"]
        self._go("CANCEL_CONFIRM")
        return [f"Ihr Termin am {say_date(*self.appointments[-1])}. Soll ich ihn absagen?"]

    def _nomatch(self, hint: str = HELP) -> list[str]:
        self.nomatch += 1
        if self.nomatch >= 3:
            self._go("END")
            return ["Leider kann ich Sie nicht verstehen. Bitte rufen Sie während der Sprechzeiten an. Auf Wiederhören!"]
        pre = "Entschuldigung, das habe ich nicht verstanden. " if self.nomatch == 1 else \
              "Das habe ich leider wieder nicht verstanden. "
        return [pre + hint]

    def _bye(self) -> list[str]:
        if self.state not in ("GREETING", "GOODBYE", "END"):
            self._go("GOODBYE")
            self._go("END")
        return ["Vielen Dank für Ihren Anruf. Auf Wiederhören!"]
