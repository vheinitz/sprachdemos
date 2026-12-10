"""Dialogmanager als endlicher Automat (FSM) mit Slot-Filling, ohne Ein-/Ausgabe.

    dm = DialogManager(store)
    prompts = dm.start()            # Begrüßung
    prompts = dm.handle("Ich möchte einen Termin vereinbaren")

Jede Antwort ist eine Liste von Sätzen für die Sprachausgabe. dm.state ist der
aktuelle Zustand, dm.path die in diesem Zug durchlaufenen Kanten (für den Graphen).

Ablauf wie in VoiceXML: Slot abfragen → bei nomatch erneut fragen (max. 3×) →
Wert vorlesen und bestätigen lassen (confirmation) → ausführen. Nennt der Anrufer
Intent und Datum in einem Satz ("am 15. Dezember einen Termin vereinbaren"),
wird die Datumsfrage übersprungen (mixed initiative).
"""
from datetime import date

import nlu
from store import AppointmentStore, lab_report_status

# Zustände mit Anzeigename für den Graphen
STATES = {
    "GREETING":         "Begrüßung",
    "GET_INTENT":       "Anliegen?",
    "IDENTIFY":         "Name?",
    "BOOK_DATE":        "Wunschdatum?",
    "BOOK_CONFIRM":     "Termin\nbestätigen",
    "RESCHED_OLD":      "Welcher\nTermin?",
    "RESCHED_NEW":      "Neues\nDatum?",
    "RESCHED_CONFIRM":  "Verschiebung\nbestätigen",
    "CANCEL_OLD":       "Welcher Termin\nabsagen?",
    "CANCEL_CONFIRM":   "Absage\nbestätigen",
    "LAB_RESULT":       "Labor-\nauskunft",
    "ANYTHING_ELSE":    "Sonst noch\netwas?",
    "GOODBYE":          "Verab-\nschiedung",
    "END":              "Ende",
}

# Alle erlaubten Übergänge (für die Zeichnung; der Automat prüft sie in _go)
EDGES = [
    ("GREETING", "GET_INTENT"),
    ("GET_INTENT", "IDENTIFY"), ("GET_INTENT", "BOOK_DATE"), ("GET_INTENT", "BOOK_CONFIRM"),
    ("GET_INTENT", "RESCHED_OLD"), ("GET_INTENT", "RESCHED_NEW"), ("GET_INTENT", "LAB_RESULT"),
    ("GET_INTENT", "ANYTHING_ELSE"), ("GET_INTENT", "GOODBYE"),
    ("IDENTIFY", "BOOK_DATE"), ("IDENTIFY", "BOOK_CONFIRM"), ("IDENTIFY", "RESCHED_OLD"),
    ("IDENTIFY", "RESCHED_NEW"), ("IDENTIFY", "LAB_RESULT"), ("IDENTIFY", "ANYTHING_ELSE"),
    ("BOOK_DATE", "BOOK_CONFIRM"), ("BOOK_CONFIRM", "BOOK_DATE"), ("BOOK_CONFIRM", "ANYTHING_ELSE"),
    ("RESCHED_OLD", "RESCHED_NEW"), ("RESCHED_NEW", "RESCHED_CONFIRM"),
    ("RESCHED_CONFIRM", "RESCHED_NEW"), ("RESCHED_CONFIRM", "ANYTHING_ELSE"),
    ("LAB_RESULT", "ANYTHING_ELSE"),
    # Absagen (Cancel) – eigener Zweig, oder mitten aus dem Verschieben heraus
    ("GET_INTENT", "CANCEL_OLD"), ("GET_INTENT", "CANCEL_CONFIRM"),
    ("IDENTIFY", "CANCEL_OLD"), ("IDENTIFY", "CANCEL_CONFIRM"),
    ("ANYTHING_ELSE", "CANCEL_OLD"), ("ANYTHING_ELSE", "CANCEL_CONFIRM"),
    ("CANCEL_OLD", "CANCEL_CONFIRM"), ("CANCEL_CONFIRM", "ANYTHING_ELSE"),
    ("RESCHED_OLD", "CANCEL_OLD"), ("RESCHED_OLD", "CANCEL_CONFIRM"),
    ("RESCHED_NEW", "CANCEL_CONFIRM"), ("RESCHED_CONFIRM", "CANCEL_CONFIRM"),
    ("CANCEL_OLD", "RESCHED_OLD"), ("CANCEL_OLD", "RESCHED_NEW"),
    ("CANCEL_CONFIRM", "RESCHED_NEW"),
    ("ANYTHING_ELSE", "GET_INTENT"), ("ANYTHING_ELSE", "IDENTIFY"), ("ANYTHING_ELSE", "BOOK_DATE"),
    ("ANYTHING_ELSE", "BOOK_CONFIRM"), ("ANYTHING_ELSE", "RESCHED_OLD"),
    ("ANYTHING_ELSE", "RESCHED_NEW"), ("ANYTHING_ELSE", "LAB_RESULT"),
    ("ANYTHING_ELSE", "GOODBYE"),
    ("GOODBYE", "END"),
]
# Hauptpfade, die der Graph immer zeichnet. Abkürzungen (Name schon bekannt,
# Datum im selben Satz, Auflegen von überall) erscheinen nur, wenn sie benutzt werden.
DRAWN_EDGES = {
    ("GREETING", "GET_INTENT"), ("GET_INTENT", "IDENTIFY"), ("GET_INTENT", "GOODBYE"),
    ("IDENTIFY", "BOOK_DATE"), ("IDENTIFY", "RESCHED_OLD"), ("IDENTIFY", "LAB_RESULT"),
    ("BOOK_DATE", "BOOK_CONFIRM"), ("BOOK_CONFIRM", "BOOK_DATE"), ("BOOK_CONFIRM", "ANYTHING_ELSE"),
    ("RESCHED_OLD", "RESCHED_NEW"), ("RESCHED_NEW", "RESCHED_CONFIRM"),
    ("RESCHED_CONFIRM", "RESCHED_NEW"), ("RESCHED_CONFIRM", "ANYTHING_ELSE"),
    ("LAB_RESULT", "ANYTHING_ELSE"), ("ANYTHING_ELSE", "GET_INTENT"),
    ("ANYTHING_ELSE", "GOODBYE"), ("GOODBYE", "END"),
    ("IDENTIFY", "CANCEL_OLD"), ("CANCEL_OLD", "CANCEL_CONFIRM"),
    ("CANCEL_CONFIRM", "ANYTHING_ELSE"), ("RESCHED_NEW", "CANCEL_CONFIRM"),
}
# Auflegen ist aus jedem Zustand möglich ("tschüss", 3× nicht verstanden)
EDGES += [(s, "GOODBYE") for s in STATES if s not in ("GREETING", "GOODBYE", "END")
          and (s, "GOODBYE") not in EDGES]

MAX_NOMATCH = 3

GREETING_TEXT = (
    "Guten Tag! Hier spricht der lokale KI-Assistent Ihrer Praxis. "
    "Ich laufe vollständig auf einem Rechner in der Praxis, Ihre Daten verlassen das Haus nicht. "
    "Ich kann Termine vereinbaren, ändern oder absagen, oder Ihnen sagen, ob Ihre Laborergebnisse vorliegen. "
    "Wie kann ich Ihnen helfen?"
)
HELP_TEXT = ("Sie können zum Beispiel sagen: Ich möchte einen Termin vereinbaren, "
             "ich möchte einen Termin ändern, ich möchte einen Termin absagen, "
             "oder: ich möchte mein Laborergebnis erfahren.")


class DialogManager:
    def __init__(self, store: AppointmentStore, today: date | None = None):
        self.store = store
        self.today = today            # None = echtes Tagesdatum; Tests setzen es fest
        self.reset()

    def reset(self):
        self.state = "GREETING"
        self.path: list[tuple[str, str]] = []
        self.patient: str | None = None           # Slot patient – gilt für das ganze Gespräch
        self.task: str | None = None              # book | reschedule | cancel | lab
        self.date: date | None = None             # Slot date
        self.time: str | None = None              # Slot time
        self.old_appt: dict | None = None         # beim Verschieben/Absagen
        self.nomatch = 0
        self.last_nlu: nlu.NLUResult | None = None

    @property
    def ended(self) -> bool:
        return self.state == "END"

    def _today(self) -> date:
        return self.today or date.today()

    def _go(self, state: str):
        assert (self.state, state) in EDGES or self.state == state, f"{self.state} → {state}"
        if state != self.state:
            self.path.append((self.state, state))
        self.state = state
        self.nomatch = 0

    # ------------------------------------------------------------------ Einstieg
    def start(self) -> list[str]:
        self.reset()
        self._go("GET_INTENT")
        return [GREETING_TEXT]

    def handle(self, text: str) -> list[str]:
        self.path = []
        if self.ended:
            return []
        r = nlu.parse(text, self._today())
        self.last_nlu = r
        # globaler Ausstieg – nicht, wenn im selben Satz noch etwas Verwertbares steckt
        if "goodbye" in r.intents and len(r.intents) == 1 and not r.date:
            return self._goodbye()
        out = getattr(self, "_on_" + self.state.lower())(r)
        return out

    # ------------------------------------------------------------------ Hilfen
    def _nomatch(self, prompt: str) -> list[str]:
        self.nomatch += 1
        if self.nomatch >= MAX_NOMATCH:
            self._go("GOODBYE")
            self._go("END")
            return ["Leider kann ich Sie nicht verstehen. Bitte rufen Sie während der "
                    "Sprechzeiten erneut an, dann hilft Ihnen das Praxisteam. Auf Wiederhören!"]
        n = self.nomatch
        return [("Entschuldigung, das habe ich nicht verstanden. " if n == 1 else
                 "Das habe ich leider wieder nicht verstanden. ") + prompt]

    def _goodbye(self) -> list[str]:
        self._go("GOODBYE")
        self._go("END")
        name = f", {self.patient}" if self.patient else ""
        return [f"Vielen Dank für Ihren Anruf{name}. Auf Wiederhören!"]

    def _anything_else(self, prefix: list[str]) -> list[str]:
        self._go("ANYTHING_ELSE")
        return prefix + ["Kann ich sonst noch etwas für Sie tun?"]

    def _check_new_date(self, d: date) -> str | None:
        """Fehlermeldung für ein unbrauchbares Wunschdatum, sonst None."""
        if d < self._today():
            return f"{nlu.say_date(d)} liegt in der Vergangenheit. Bitte nennen Sie ein anderes Datum."
        if d.weekday() == 6:
            return "Sonntags ist die Praxis geschlossen. Bitte nennen Sie einen anderen Tag."
        existing = self.store.find(self.patient, d)
        moving_same_day = self.old_appt and existing and existing["id"] == self.old_appt["id"]
        if existing and not moving_same_day:
            return (f"Am {nlu.say_date(d)} haben Sie bereits einen Termin. "
                    "Bitte nennen Sie ein anderes Datum.")
        return None

    def _list_appointments(self) -> str:
        appts = self.store.booked_for(self.patient)
        days = [nlu.say_date(self.store.day_of(a), self.store.time_of(a)) for a in appts]
        if len(days) == 1:
            return f"Ich habe einen Termin für Sie: {days[0]}."
        return f"Ich habe {len(days)} Termine für Sie: " + "; ".join(days[:-1]) + f" und {days[-1]}."

    # ------------------------------------------------------------------ Routing nach Intent
    def _route(self, r: nlu.NLUResult) -> list[str] | None:
        if "cancel_appointment" in r.intents:
            self.task = "cancel"
        elif "reschedule_appointment" in r.intents:
            self.task = "reschedule"
        elif "book_appointment" in r.intents:
            self.task = "book"
        elif "lab_result_inquiry" in r.intents:
            self.task = "lab"
        else:
            return None
        # Datum aus demselben Satz merken (mixed initiative)
        self.date, self.time = r.date, r.time
        if not self.patient:
            self._go("IDENTIFY")
            return ["Gerne. Damit ich Sie zuordnen kann, nennen Sie mir bitte Ihren Vor- und Nachnamen."]
        return self._start_task()

    def _start_task(self, prefix: list[str] | None = None) -> list[str]:
        prefix = prefix or []
        if self.task == "book":
            if self.date:
                return prefix + self._accept_book_date(self.date, self.time)
            self._go("BOOK_DATE")
            return prefix + ["Wann möchten Sie den Termin? Nennen Sie mir bitte Ihr Wunschdatum."]
        if self.task == "reschedule":
            if not self.store.booked_for(self.patient):
                return self._anything_else(prefix + [f"Für {self.patient} ist derzeit kein Termin eingetragen."])
            self._go("RESCHED_OLD")
            if self.date:
                return prefix + self._on_resched_old(nlu.NLUResult(text="", date=self.date))
            return prefix + ["Welchen Termin möchten Sie ändern? Nennen Sie mir bitte das Datum.",
                             self._list_appointments()]
        if self.task == "cancel":
            appts = self.store.booked_for(self.patient)
            if not appts:
                return self._anything_else(prefix + [f"Für {self.patient} ist derzeit kein Termin eingetragen."])
            self._go("CANCEL_OLD")
            if self.date:
                return prefix + self._on_cancel_old(nlu.NLUResult(text="", date=self.date))
            if len(appts) == 1:     # nur ein Termin: nicht erst fragen, welcher
                return prefix + self._confirm_cancel(appts[0])
            return prefix + ["Welchen Termin möchten Sie absagen? Nennen Sie mir bitte das Datum.",
                             self._list_appointments()]
        if self.task == "lab":
            self._go("LAB_RESULT")
            status = lab_report_status(self.patient)
            if status in ("final", "amended", "corrected"):
                msg = "Ihr Laborbefund liegt vor. Bitte besprechen Sie ihn mit Ihrem Arzt."
            else:   # registered | partial | preliminary
                msg = (f"Für {self.patient} liegen noch keine Laborergebnisse vor. "
                       "Sobald sie da sind, können Sie gerne wieder anrufen.")
            return self._anything_else(prefix + [msg])
        raise ValueError(self.task)

    # ------------------------------------------------------------------ Zustände
    def _on_get_intent(self, r):
        out = self._route(r)
        if out is not None:
            return out
        if r.deny:
            return self._goodbye()
        return self._nomatch(HELP_TEXT)

    def _on_identify(self, r):
        name = nlu.parse_name(r.text)
        if not name:
            return self._nomatch("Bitte nennen Sie mir Ihren Vor- und Nachnamen.")
        self.patient = name
        return self._start_task([f"Danke, {name}."])

    # --- Termin vereinbaren
    def _accept_book_date(self, d, t):
        err = self._check_new_date(d)
        if err:
            self._go("BOOK_DATE")
            return [err]
        self.date, self.time = d, t
        self._go("BOOK_CONFIRM")
        return [f"Ich wiederhole: {nlu.say_date(d, t)}. Ist das richtig?"]

    def _on_book_date(self, r):
        if not r.date:
            return self._nomatch("Bitte nennen Sie ein Datum, zum Beispiel: am fünfzehnten Dezember, "
                                 "oder: nächsten Montag.")
        return self._accept_book_date(r.date, r.time)

    def _on_book_confirm(self, r):
        if r.date and (r.date, r.time) != (self.date, self.time):   # "nein, am 16." → neues Datum
            return self._accept_book_date(r.date, r.time)
        if r.affirm:
            self.store.book(self.patient, self.date, self.time)
            return self._anything_else([f"Ihr Termin am {nlu.say_date(self.date, self.time)} ist eingetragen."])
        if r.deny:
            self._go("BOOK_DATE")
            return ["Welches Datum möchten Sie stattdessen?"]
        return self._nomatch(f"Ist {nlu.say_date(self.date, self.time)} richtig? Bitte antworten Sie mit ja oder nein.")

    # --- Termin ändern (Reschedule)
    def _switch_to_cancel(self, r) -> list[str] | None:
        """'Ich möchte ihn doch lieber absagen' mitten im Verschieben."""
        if "cancel_appointment" not in r.intents:
            return None
        self.task = "cancel"
        if self.old_appt:
            return self._confirm_cancel(self.old_appt)
        only = self._only_appointment()
        if only and not r.date:
            return self._confirm_cancel(only)
        self._go("CANCEL_OLD")
        if r.date:
            return self._on_cancel_old(r)
        return ["Gerne. Welchen Termin möchten Sie absagen? " + self._list_appointments()]

    def _only_appointment(self) -> dict | None:
        appts = self.store.booked_for(self.patient)
        return appts[0] if len(appts) == 1 else None

    def _on_resched_old(self, r):
        out = self._switch_to_cancel(r)
        if out is not None:
            return out
        if not r.date and r.affirm and self._only_appointment():   # "ja" auf den einzigen genannten
            r.date = self.store.day_of(self._only_appointment())
        if not r.date:
            return self._nomatch("Welchen Termin möchten Sie ändern? " + self._list_appointments())
        appt = self.store.find(self.patient, r.date)
        if not appt:
            self.nomatch += 1
            if self.nomatch >= MAX_NOMATCH:
                return self._nomatch("")
            return [f"Am {nlu.say_date(r.date)} habe ich keinen Termin für Sie. " + self._list_appointments()
                    + " Welchen davon möchten Sie ändern?"]
        self.old_appt = appt
        self._go("RESCHED_NEW")
        return [f"Ich habe Ihren Termin am {nlu.say_date(r.date, self.store.time_of(appt))} gefunden. "
                "Was ist Ihr neues Wunschdatum?"]

    def _accept_resched_date(self, d, t):
        old_day = self.store.day_of(self.old_appt)
        if d == old_day and t == self.store.time_of(self.old_appt):
            self._go("RESCHED_NEW")
            return ["Das ist derselbe Termin. Bitte nennen Sie ein anderes Datum."]
        err = self._check_new_date(d)
        if err:
            self._go("RESCHED_NEW")
            return [err]
        self.date, self.time = d, t
        self._go("RESCHED_CONFIRM")
        return [f"Ich verschiebe Ihren Termin vom {nlu.say_date(old_day)} auf {nlu.say_date(d, t)}. "
                "Ist das richtig?"]

    def _on_resched_new(self, r):
        out = self._switch_to_cancel(r)
        if out is not None:
            return out
        if not r.date:
            return self._nomatch("Bitte nennen Sie Ihr neues Wunschdatum.")
        return self._accept_resched_date(r.date, r.time)

    def _on_resched_confirm(self, r):
        out = self._switch_to_cancel(r)
        if out is not None:
            return out
        if r.date and (r.date, r.time) != (self.date, self.time):
            return self._accept_resched_date(r.date, r.time)
        if r.affirm:
            self.store.reschedule(self.old_appt["id"], self.date, self.time)
            self.old_appt = None
            return self._anything_else([f"Erledigt. Ihr neuer Termin ist am {nlu.say_date(self.date, self.time)}."])
        if r.deny:
            self._go("RESCHED_NEW")
            return ["Welches andere Wunschdatum möchten Sie?"]
        return self._nomatch("Soll ich den Termin so verschieben? Bitte antworten Sie mit ja oder nein.")

    # --- Termin absagen (Cancel) – FHIR: status=cancelled, nicht löschen
    def _confirm_cancel(self, appt):
        self.old_appt = appt
        self._go("CANCEL_CONFIRM")
        when = nlu.say_date(self.store.day_of(appt), self.store.time_of(appt))
        return [f"Ihr Termin am {when}. Soll ich ihn absagen?"]

    def _on_cancel_old(self, r):
        if "reschedule_appointment" in r.intents:      # doch lieber verschieben
            self.task = "reschedule"
            self._go("RESCHED_OLD")
            if r.date:
                return self._on_resched_old(r)
            return ["Gerne. Welchen Termin möchten Sie verschieben? " + self._list_appointments()]
        if not r.date and r.affirm and self._only_appointment():
            return self._confirm_cancel(self._only_appointment())
        if not r.date:
            return self._nomatch("Welchen Termin möchten Sie absagen? " + self._list_appointments())
        appt = self.store.find(self.patient, r.date)
        if not appt:
            self.nomatch += 1
            if self.nomatch >= MAX_NOMATCH:
                return self._nomatch("")
            return [f"Am {nlu.say_date(r.date)} habe ich keinen Termin für Sie. " + self._list_appointments()
                    + " Welchen davon möchten Sie absagen?"]
        return self._confirm_cancel(appt)

    def _on_cancel_confirm(self, r):
        if "reschedule_appointment" in r.intents:      # "nein, lieber verschieben"
            self.task = "reschedule"
            self._go("RESCHED_NEW")
            return ["Gerne. Auf welches Datum möchten Sie den Termin verschieben?"]
        if r.date and r.date != self.store.day_of(self.old_appt):   # anderer Termin gemeint
            appt = self.store.find(self.patient, r.date)
            if appt:
                return self._confirm_cancel(appt)
            return [f"Am {nlu.say_date(r.date)} habe ich keinen Termin für Sie. " + self._list_appointments()
                    + " Soll ich den genannten Termin absagen?"]
        when = nlu.say_date(self.store.day_of(self.old_appt), self.store.time_of(self.old_appt))
        if r.affirm:
            self.store.cancel(self.old_appt["id"])
            self.old_appt = None
            return self._anything_else([f"Ihr Termin am {when} ist abgesagt."])
        if r.deny:
            self.old_appt = None
            return self._anything_else([f"Gut, Ihr Termin am {when} bleibt bestehen."])
        return self._nomatch(f"Soll ich Ihren Termin am {when} absagen? Bitte antworten Sie mit ja oder nein.")

    # --- Abschluss
    def _on_anything_else(self, r):
        out = self._route(r)
        if out is not None:
            return out
        if r.deny:
            return self._goodbye()
        if r.affirm:
            self._go("GET_INTENT")
            return ["Was kann ich für Sie tun?"]
        return self._nomatch("Kann ich sonst noch etwas für Sie tun? " + HELP_TEXT)
