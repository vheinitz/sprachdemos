"""Startet den archivierten Prototyp archive/termin (Telefonassistent Arztpraxis) als eigenen Prozess.

Der Prototyp vereint fast alles aus Ast 1: faster-whisper small + Silero-VAD (asr.py),
Regex-NLU (nlu.py), FSM mit 14 Zuständen (dialog.py), Piper (tts.py), FHIR-Appointment-Store
(store.py), Tkinter-GUI mit Avatar und Zustandsgraph (app.py). Er hat
eigene Module app.py, nlu.py usw., deshalb läuft er in einem eigenen Prozess – mit der venv der Demos.
Ohne Häkchen „mit Mikrofon“ startet er mit --no-mic (Eingabe per Textfeld).
Weitere Argumente werden durchgereicht, z. B.  --no-tts --autostart  oder  --feed datei.txt
"""
META = {
    "title": "Telefonassistent Arztpraxis (Prototyp termin)",
    "group": 8, "order": 1,
    "summary": "Startet den fertigen Offline-Prototyp aus archive/termin: Termine vereinbaren, ändern, absagen, "
               "Laborauskunft – Avatar, Zustandsgraph, Terminliste. Für eine Live-Demo vor Publikum eignet sich "
               "der Testmodus --feed <datei> (Anrufersätze zeilenweise, je 1 s nach jedem Assistentenzug) mit "
               "--store /tmp/demo.json. Die Abnahmefälle (5 Gespräche, NLU-Einzelfälle) stehen in "
               "archive/termin/PROMPT_REPRODUKTION.md Teil C; test_dialog.py prüft sie ohne Audio.",
    "technik": ["Prototyp", "Live-Demo", "FHIR Appointment", "Avatar", "Halbduplex", "--feed Testmodus"],
    "links": [("Quelltext des Prototyps (archive/termin)",
               "https://github.com/vheinitz/sprachdemos/tree/main/archive/termin"),
              ("HL7 FHIR Appointment", "https://hl7.org/fhir/appointment.html")],
    "requires": ["faster_whisper", "sounddevice", "piper_tts"],
    "mic": True, "gui": True,
}

import signal
import subprocess
import sys
from pathlib import Path

import common
from common import say

TERMIN = common.ROOT / "archive" / "termin"
PY = sys.executable

extra = [a for a in sys.argv[1:] if a != "--mic"]
if "--smoke" in extra:
    # Selbsttest ohne Fenster: nur die Dialogtests des Prototyps laufen lassen
    r = subprocess.run([PY, "test_dialog.py"], cwd=TERMIN, capture_output=True, text=True)
    say(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-500:])
    say("smoke ok" if r.returncode == 0 else f"smoke FEHLER {r.returncode}")
    sys.exit(r.returncode)

cmd = [PY, "-u", "app.py"] + ([] if "--mic" in sys.argv else ["--no-mic"]) + extra
if "--no-tts" not in extra and not any(a.startswith("--voice") for a in extra):
    cmd += ["--voice", str(common.voice_path())]      # der Prototyp kennt den Ordner voices/ der Demos nicht
say("Starte: " + " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)) + f"   (in {TERMIN})")
say("Das Fenster des Prototyps öffnet sich nach dem Laden der Modelle (einige Sekunden).")
p = subprocess.Popen(cmd, cwd=TERMIN, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
# „Stopp“ im Launcher schickt SIGTERM an diese Demo – den Prototyp dann mitbeenden
signal.signal(signal.SIGTERM, lambda *_: (p.terminate(), sys.exit(0)))
try:
    for line in p.stdout:
        if "Missing phoneme" not in line:          # Piper-Warnung zu einem Sonderzeichen, harmlos
            print(line, end="", flush=True)
finally:
    p.terminate()
