"""Persistente Terminablage als Liste von HL7-FHIR-Appointment-Ressourcen (JSON).

Feldnamen folgen FHIR (https://hl7.org/fhir/appointment.html), bewusst vereinfacht:
  * status  – booked | cancelled  (FHIR-Wertebereich, hier nur diese zwei genutzt)
  * start   – ISO 8601. FHIR verlangt einen Zeitpunkt (instant); ist keine Uhrzeit
              genannt, steht hier nur das Datum – Vereinfachung für die Demo.
  * participant[].actor.display – Name des Patienten (keine Patient-Ressource,
              keine Identifikation über Versichertennummer o. ä.).
  * Absagen (Cancel): status=cancelled + cancellationReason – nie physisch löschen.
  * Verschieben (Reschedule) wie in FHIR R5: alter Termin → status=cancelled mit
    cancellationReason, neuer Termin → booked mit replaces-Verweis auf den alten.

Laborauskunft entspricht FHIR DiagnosticReport; in dieser Demo existieren keine
Befunde, lab_report_status() liefert daher immer "registered" (= noch nicht fertig).
"""
import json
import threading
import uuid
from datetime import date, datetime
from pathlib import Path

DEFAULT_FILE = Path(__file__).with_name("appointments.json")


class AppointmentStore:
    def __init__(self, path: Path = DEFAULT_FILE):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.listeners = []          # Callbacks für die GUI-Liste

    # --------------------------------------------------------------- Datei
    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, items: list[dict]):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)       # atomar: kein halb geschriebenes JSON bei Absturz
        for cb in self.listeners:
            cb()

    # --------------------------------------------------------------- Abfragen
    @staticmethod
    def _patient(a: dict) -> str:
        return a["participant"][0]["actor"]["display"]

    @staticmethod
    def day_of(a: dict) -> date:
        return date.fromisoformat(a["start"][:10])

    @staticmethod
    def time_of(a: dict) -> str | None:
        return a["start"][11:16] or None

    def all(self) -> list[dict]:
        with self.lock:
            return self._load()

    def booked_for(self, patient: str) -> list[dict]:
        key = patient.casefold()
        return sorted((a for a in self.all()
                       if a["status"] == "booked" and self._patient(a).casefold() == key),
                      key=lambda a: a["start"])

    def find(self, patient: str, day: date) -> dict | None:
        return next((a for a in self.booked_for(patient) if self.day_of(a) == day), None)

    # --------------------------------------------------------------- Änderungen
    @staticmethod
    def _start(day: date, time: str | None) -> str:
        return f"{day.isoformat()}T{time}:00" if time else day.isoformat()

    def book(self, patient: str, day: date, time: str | None = None, replaces: str | None = None) -> dict:
        appt = {
            "resourceType": "Appointment",
            "id": str(uuid.uuid4()),
            "status": "booked",
            "start": self._start(day, time),
            "created": datetime.now().isoformat(timespec="seconds"),
            "description": "Telefonisch über lokalen KI-Assistenten vereinbart",
            "participant": [{"actor": {"display": patient}, "status": "accepted"}],
        }
        if replaces:
            appt["replaces"] = [{"reference": f"Appointment/{replaces}"}]
        with self.lock:
            items = self._load()
            items.append(appt)
            self._save(items)
        return appt

    def reschedule(self, appt_id: str, day: date, time: str | None = None) -> dict:
        with self.lock:
            items = self._load()
            old = next(a for a in items if a["id"] == appt_id)
            old["status"] = "cancelled"
            old["cancellationReason"] = {"text": "Vom Patienten telefonisch verschoben"}
            old["cancellationDate"] = datetime.now().isoformat(timespec="seconds")
            self._save(items)
            patient = self._patient(old)
        return self.book(patient, day, time, replaces=appt_id)

    def cancel(self, appt_id: str) -> dict:
        """Absage: Termin bleibt erhalten (Nachvollziehbarkeit), nur status=cancelled."""
        with self.lock:
            items = self._load()
            appt = next(a for a in items if a["id"] == appt_id)
            appt["status"] = "cancelled"
            appt["cancellationReason"] = {"text": "Vom Patienten telefonisch abgesagt"}
            appt["cancellationDate"] = datetime.now().isoformat(timespec="seconds")
            self._save(items)
        return appt


def lab_report_status(patient: str) -> str:
    """FHIR DiagnosticReport.status – Demo: Befunde liegen nie vor."""
    return "registered"
