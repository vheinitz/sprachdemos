#!/usr/bin/env python3
"""Gesprächstests ohne Audio: python test_dialog.py  (Ausgabe -v zeigt die Dialoge)."""
import sys
import tempfile
from datetime import date
from pathlib import Path

import nlu
from dialog import DialogManager
from store import AppointmentStore

TODAY = date(2026, 12, 8)   # Dienstag
VERBOSE = "-v" in sys.argv


def run(dm, turns, expect_states):
    dm.start()
    for text, exp in zip(turns, expect_states):
        out = dm.handle(text)
        if VERBOSE:
            print(f"  👤 {text}\n  🤖 {' '.join(out)}   [{dm.state}]")
        assert dm.state == exp, f"nach {text!r}: {dm.state} != {exp} ({dm.last_nlu})"
    return dm


def new_dm():
    path = Path(tempfile.mkdtemp()) / "appointments.json"
    return DialogManager(AppointmentStore(path), today=TODAY)


def test_nlu():
    cases = {
        "am 12. Dezember": date(2026, 12, 12),
        "Am zwölften Dezember bitte": date(2026, 12, 12),
        "den einundzwanzigsten Januar": date(2027, 1, 21),
        "15.12.": date(2026, 12, 15),
        "am 3.1.2027 um 10:30 Uhr": date(2027, 1, 3),
        "nächsten Montag": date(2026, 12, 14),
        "Dienstag": date(2026, 12, 15),        # nie "heute"
        "morgen früh": date(2026, 12, 9),
        "übermorgen": date(2026, 12, 10),
        "in zwei Wochen": date(2026, 12, 22),
        "Guten Morgen": None,
        "den 16.": date(2026, 12, 16),
        "am fünften": date(2027, 1, 5),        # 5. ist vorbei → nächster Monat
        "um 16. Uhr": None,
        "am 1. März": date(2027, 3, 1),        # ohne Jahr: nächstes Vorkommen
    }
    for text, exp in cases.items():
        got = nlu.parse(text, TODAY).date
        assert got == exp, f"{text!r}: {got} != {exp}"
    assert nlu.parse("um 14 Uhr", TODAY).time == "14:00"
    assert nlu.parse("am 3.1. um 10:30 Uhr", TODAY).time == "10:30"
    assert nlu.parse("Ich möchte einen Termin vereinbaren.", TODAY).intents == {"book_appointment"}
    assert nlu.parse("Ich möchte meinen Termin ändern", TODAY).intents == {"reschedule_appointment"}
    assert nlu.parse("Kann ich den Termin verschieben?", TODAY).intents == {"reschedule_appointment"}
    assert nlu.parse("Ich möchte mein Laborergebnis erfahren", TODAY).intents == {"lab_result_inquiry"}
    assert nlu.parse("Nein, danke.", TODAY).deny
    assert nlu.parse("Ja, genau.", TODAY).affirm
    assert nlu.parse("Ja, nein, doch nicht.", TODAY).deny
    assert nlu.parse_name("Mein Name ist Max Mustermann.") == "Max Mustermann"
    assert nlu.parse_name("Erika Musterfrau") == "Erika Musterfrau"
    assert nlu.parse_name("Ich möchte einen Termin") is None
    assert nlu.say_date(date(2026, 12, 12), "10:30") == "Samstag, den zwölften Dezember um 10 Uhr 30"
    assert nlu.say_date(date(2027, 1, 21)) == "Donnerstag, den einundzwanzigsten Januar 2027"


def test_book_reschedule_lab():
    dm = new_dm()
    run(dm, [
        "Ich möchte einen Termin vereinbaren.",
        "Mein Name ist Max Mustermann.",
        "Am 15. Dezember.",
        "Ja.",
        "Ja, ich möchte einen Termin ändern.",
        "Am 16. Dezember",            # gibt es nicht
        "Den 15. Dezember",
        "Am 17. Dezember um 9 Uhr",
        "Nein.",
        "18.12.",
        "Ja, bitte.",
        "Ich möchte mein Laborergebnis erfahren.",
        "Nein, danke.",
    ], [
        "IDENTIFY", "BOOK_DATE", "BOOK_CONFIRM", "ANYTHING_ELSE",
        "RESCHED_OLD", "RESCHED_OLD", "RESCHED_NEW", "RESCHED_CONFIRM", "RESCHED_NEW",
        "RESCHED_CONFIRM", "ANYTHING_ELSE", "ANYTHING_ELSE", "END",
    ])
    appts = dm.store.all()
    assert [(a["start"], a["status"]) for a in appts] == [("2026-12-15", "cancelled"), ("2026-12-18", "booked")]
    assert appts[1]["replaces"][0]["reference"] == f"Appointment/{appts[0]['id']}"
    assert appts[1]["participant"][0]["actor"]["display"] == "Max Mustermann"


def test_mixed_initiative_and_errors():
    dm = new_dm()
    run(dm, [
        "Ich will am 1.12.2026 einen Termin machen",    # Vergangenheit → BOOK_DATE
        "Erika Musterfrau",
        "Sonntag",                                       # geschlossen
        "Montag um 14 Uhr",
        "Nein, lieber am Mittwoch",                      # neues Datum direkt in der Ablehnung
        "Ja",
        "Ja",                                            # "sonst noch etwas?" – ja ohne Anliegen
        "Termin verschieben",
        "Mittwoch",                                      # 16.12. gefunden
        "Mittwoch",                                      # derselbe → nochmal
        "Tschüss",
    ], [
        "IDENTIFY", "BOOK_DATE", "BOOK_DATE", "BOOK_CONFIRM", "BOOK_CONFIRM", "ANYTHING_ELSE",
        "GET_INTENT", "RESCHED_OLD", "RESCHED_NEW", "RESCHED_NEW", "END",
    ])
    assert [a["start"] for a in dm.store.all()] == ["2026-12-09"]


def test_nomatch_and_persistence():
    dm = new_dm()
    run(dm, ["Blabla", "Hm", "Was?"], ["GET_INTENT", "GET_INTENT", "END"])
    # Termin bleibt über eine neue Sitzung (neuer DialogManager, gleiche Datei) erhalten
    dm = new_dm()
    run(dm, ["Termin vereinbaren", "Max Mustermann", "am 21.12.", "Ja", "Nein"],
        ["IDENTIFY", "BOOK_DATE", "BOOK_CONFIRM", "ANYTHING_ELSE", "END"])
    dm2 = DialogManager(AppointmentStore(dm.store.path), today=TODAY)
    run(dm2, ["Ich möchte meinen Termin am 21.12. verschieben", "max mustermann"],
        ["IDENTIFY", "RESCHED_NEW"])
    # Verschieben ohne vorhandene Termine
    dm3 = new_dm()
    run(dm3, ["Termin ändern", "Otto Normal"], ["IDENTIFY", "ANYTHING_ELSE"])


def test_cancel():
    assert nlu.parse("Ich möchte meinen Termin absagen", TODAY).intents == {"cancel_appointment"}
    assert "cancel_appointment" in nlu.parse("Können Sie den Termin löschen?", TODAY).intents
    assert "cancel_appointment" in nlu.parse("Ich kann den Termin nicht wahrnehmen", TODAY).intents
    assert "cancel_appointment" in nlu.parse("Bitte stornieren", TODAY).intents

    dm = new_dm()
    run(dm, [
        "Termin vereinbaren", "Max Mustermann", "am 15.12.", "ja",
        "Ja, noch einen am 17.12. um 9 Uhr", "ja",
        "Ich möchte einen Termin absagen",       # 2 Termine → welcher?
        "den 16.",                               # nur Tag → 16.12., gibt es nicht
        "den 15. Dezember",
        "Ja",                                    # abgesagt
        "Ich möchte meinen Termin löschen",      # nur noch einer → direkt nachfragen
        "Nein",                                  # bleibt
        "Nein danke",
    ], [
        "IDENTIFY", "BOOK_DATE", "BOOK_CONFIRM", "ANYTHING_ELSE", "BOOK_CONFIRM", "ANYTHING_ELSE",
        "CANCEL_OLD", "CANCEL_OLD", "CANCEL_CONFIRM", "ANYTHING_ELSE",
        "CANCEL_CONFIRM", "ANYTHING_ELSE", "END",
    ])
    st = [(a["start"], a["status"], a.get("cancellationReason", {}).get("text")) for a in dm.store.all()]
    assert st == [("2026-12-15", "cancelled", "Vom Patienten telefonisch abgesagt"),
                  ("2026-12-17T09:00:00", "booked", None)], st

    # mitten im Verschieben doch absagen; und aus der Absage heraus doch verschieben
    path = dm.store.path
    dm2 = DialogManager(AppointmentStore(path), today=TODAY)
    run(dm2, ["Ich möchte meinen Termin ändern", "Max Mustermann", "17.12.",
              "Ach, sagen Sie ihn lieber ab", "ja",
              "Termin vereinbaren", "21.12.", "ja",
              "Den Termin am 21.12. absagen", "Nein, lieber verschieben", "22.12.", "ja", "tschüss"],
        ["IDENTIFY", "RESCHED_OLD", "RESCHED_NEW", "CANCEL_CONFIRM", "ANYTHING_ELSE",
         "BOOK_DATE", "BOOK_CONFIRM", "ANYTHING_ELSE",
         "CANCEL_CONFIRM", "RESCHED_NEW", "RESCHED_CONFIRM", "ANYTHING_ELSE", "END"])
    booked = [a["start"] for a in dm2.store.all() if a["status"] == "booked"]
    assert booked == ["2026-12-22"], booked


def test_single_appointment_shortcuts():
    dm = new_dm()
    run(dm, ["Termin vereinbaren", "Max Mustermann", "am 15.12.", "ja",
             "Ich möchte meinen Termin ändern", "Ach, sagen Sie ihn lieber ab", "ja", "nein"],
        ["IDENTIFY", "BOOK_DATE", "BOOK_CONFIRM", "ANYTHING_ELSE",
         "RESCHED_OLD", "CANCEL_CONFIRM", "ANYTHING_ELSE", "END"])
    assert [a["status"] for a in dm.store.all()] == ["cancelled"]
    dm = new_dm()
    run(dm, ["Termin vereinbaren", "Max Mustermann", "am 15.12.", "ja",
             "Termin verschieben", "ja", "am 16.12.", "ja", "nein"],
        ["IDENTIFY", "BOOK_DATE", "BOOK_CONFIRM", "ANYTHING_ELSE",
         "RESCHED_OLD", "RESCHED_NEW", "RESCHED_CONFIRM", "ANYTHING_ELSE", "END"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            if VERBOSE:
                print(f"\n== {name}")
            fn()
            print(f"ok  {name}")
