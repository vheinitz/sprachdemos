# Reproduktion: Lokaler KI-Telefonassistent (Terminvereinbarung)

Erstellt am 2026-12-09 von Claude Code (Opus 5.5) auf ausdrücklichen Auftrag:

> „kannst du bitte ein prompt in einer Datei hinterlegen samt dieser Anfrage. Damit man
> dieses Ergebnis - die Telefon-Assistent app - exact auf einem anderen Rechner
> reproduzieren kann? Bitte alle hinweise zum installieren aller pakete (whisper nur
> wahrscheinlich)“

Referenzstand: `~/development/eval/fine/termin/` (Ubuntu 24.04.4, Python 3.12.3),
alle Tests in `test_dialog.py` grün (6 Testgruppen).

**Wichtig zu „exakt“:** Ein Prompt reproduziert *Verhalten*, keinen identischen Code –
ein Sprachmodell schreibt jedes Mal etwas anders. Für eine bitgleiche Kopie den Ordner
kopieren (`app.py asr.py dialog.py nlu.py store.py tts.py test_dialog.py`, ohne `.venv/`,
`__pycache__/`, `appointments.json`) und nur Teil A ausführen. Der Prompt in Teil B ist für
den Neuaufbau gedacht; die Testfälle in Teil C sind die Abnahme, an der man erkennt, ob
das Ergebnis gleichwertig ist.

---

## Teil A – Installation auf dem Zielrechner

Benötigt wird nur **Whisper** (faster-whisper) als Spracherkennung. Vosk und die
Skripte aus `../vosk`, `../mixed` werden **nicht** gebraucht.

### A1. Systempakete (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install python3 python3-venv python3-full python3-tk libportaudio2 ffmpeg
```

| Paket | Wofür |
|---|---|
| `python3-venv`, `python3-full` | Ubuntu ≥ 23.04 verbietet `pip install` ins System (PEP 668, „externally-managed-environment“) → immer venv |
| `python3-tk` | GUI (Tkinter) |
| `libportaudio2` | Mikrofon/Lautsprecher über `sounddevice` |
| `ffmpeg` | optional, nur für Audio-Dateien in Tests/Konvertierung |

Kein GPU nötig (Referenz lief auf CPU, int8). Audio läuft über PipeWire/PulseAudio.

### A2. Projektordner und venv

```bash
mkdir -p ~/development/eval/fine/termin && cd ~/development/eval/fine/termin
python3 -m venv .venv
source .venv/bin/activate
pip install --only-binary=:all: \
    "faster-whisper==1.2.1" "av==14.2.0" "sounddevice==0.5.6" "piper-tts==1.9.0"
pip check        # muss "No broken requirements found." melden
```

**Versionsfallen (gemessen, nicht raten):**
- **faster-whisper 1.2.1 + PyAV ≥ 15 stürzt beim Lesen von Audiodateien ab**
  (`TypeError: open() got an unexpected keyword argument 'metadata_errors'`). Deshalb
  `av==14.2.0`. `--only-binary=:all:` ist nötig, sonst versucht pip ältere PyAV-Versionen aus
  dem Quelltext zu bauen und scheitert.
- piper-tts ≥ 1.4 heißt als Modul `piper_tts` (`import piper` gibt eine DeprecationWarning).

Vollständiger Referenzstand der venv (`pip freeze`), falls man exakt pinnen will:

```
anyio==4.16.0  av==14.2.0  cffi==2.1.1  click==8.5.1  ctranslate2==4.9.2
faster-whisper==1.2.1  filelock==4.3.3  flatbuffers==25.12.19  fsspec==2026.9.0
h11==0.16.0  hf-xet==1.8.2  httpcore2==2.18.1  httpx2==2.18.1  huggingface_hub==2.6.0
idna==3.21  numpy==2.5.5  onnxruntime==1.32.0  packaging==26.4  pathvalidate==3.3.1
piper-tts==1.9.0  protobuf==7.36.2  pycparser==3.12  PyYAML==6.0.4  sounddevice==0.5.6
tokenizers==0.23.3  tqdm==4.70.1  truststore==0.10.5  typing_extensions==4.16.0
```

### A3. Modelle herunterladen (einmalig, danach läuft alles offline)

**Whisper `small`** (~480 MB, landet in `~/.cache/huggingface/hub/`):

```bash
.venv/bin/python -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"
```

Silero-VAD ist in faster-whisper enthalten, kein eigener Download.

**Piper-Stimme Thorsten (Deutsch, medium, ~63 MB)** – die App sucht in dieser Reihenfolge:
`~/.greetmate/piper_voices/`, `~/.local/share/piper/`, `<projekt>/voices/`.

```bash
mkdir -p ~/development/eval/fine/termin/voices && cd ~/development/eval/fine/termin/voices
BASE=https://huggingface.co/rhasspy/piper-voices/resolve/main/de/de_DE/thorsten/medium
wget "$BASE/de_DE-thorsten-medium.onnx" "$BASE/de_DE-thorsten-medium.onnx.json"
# optional zweite Stimme (für Tests "Anrufer"):
BASE=https://huggingface.co/rhasspy/piper-voices/resolve/main/de/de_DE/kerstin/low
wget "$BASE/de_DE-kerstin-low.onnx" "$BASE/de_DE-kerstin-low.onnx.json"
```

Beide Dateien (`.onnx` **und** `.onnx.json`) sind nötig.

### A4. Prüfen

```bash
cd ~/development/eval/fine/termin
.venv/bin/python -c "import sounddevice as sd; print(sd.query_devices())"   # Mikrofon sichtbar?
.venv/bin/python test_dialog.py          # Dialoglogik ohne Audio
.venv/bin/python app.py --no-mic         # GUI + Sprachausgabe, Eingabe per Textfeld
.venv/bin/python app.py                  # komplett mit Mikrofon
```

**Mikrofonpegel:** In der GUI links unter dem Avatar. Sprache sollte bei etwa −20 … −30 dB
liegen. Auf dem Referenzrechner lag sie bei −50 dB (zu leise) → Eingangsverstärkung in
`pavucontrol` → „Eingabegeräte“ erhöhen. Silero-VAD funktioniert zwar auch leise, Whisper
erkennt dann aber schlechter.

---

## Teil B – Prompt für Claude Code (Neuaufbau)

Den folgenden Block in einer Claude-Code-Sitzung im leeren Ordner `termin/` einfügen
(nachdem Teil A erledigt ist).

````text
Baue in diesem Ordner einen lokalen KI-Telefonassistenten für eine Arztpraxis
(Terminvereinbarung) in Python 3.12. Die venv .venv existiert bereits mit
faster-whisper==1.2.1, av==14.2.0, sounddevice, piper-tts==1.9.0. Alles muss offline
laufen. Keine Cloud-Dienste, kein LLM – die Sprachverarbeitung ist regelbasiert.

## Ursprüngliche Anforderung (wörtlich, mit Tippfehlern)

"Kannst du mit bitte dann regex oder nach anderen grammar erkennung basiert eine einfaches
Dialogsystem für die Terminvereinbarung implementieren? Der Tel-Assistent stellt sich
vor,sagt es sei ein lokaler KI assistent und sagt dass er termine aufnehmen ondern oder
laborergebnisse mitteilen kann. Danach wartet er auf "ich möchte ein termin vereinbaren" -
wann - am ... datum-.danach widerholen des Datums. Termin wird irgendwo eingetragen
persistent, Oder ich möchte Termin ändern - danach sagt er welchen. man sagt datum, wenn
zu dem datum was hinterlegt - fird bestätigt, dan fragt er nach anderem Wunschdatum danach
bestätigt. Oder ich möchte laborergebnis erfahren. es wird gesagt es liegen noch keine
ergebnisse vor. jedes mal fragt der assistent, wenn ein anliegen erledigt, ob er/sie doch
was tun könnte. wenn nein - dann verabschiedet sich und ende. Das soll lokal laufen, Ein
GUI mit Avatar soll ssistenten symbolysieren, ein graph soll zeige, wo sich der gespräch
gerade befindet Ich muzss auf dem Rechner evtl soger in ../dialog ein TTS haben. Bitte
benutze zu Sprachausgabe TTS. Als eingabe whisper aus dem live script"

Erweiterung danach: "Bei Termin ändern würde noch löschen oder absagen gehen"

## Getroffene Entscheidungen

1. Standardterminologie: Intent/Slot (wie W3C SRGS/SISR, VoiceXML), Dialogmanager als
   endlicher Automat (FSM), Termine als HL7-FHIR-Appointment-Ressourcen, Laborauskunft
   nach FHIR-DiagnosticReport-Status. Bezeichner in Code englisch, Texte deutsch.
2. Der Anrufer wird beim ersten Anliegen nach Vor- und Nachnamen gefragt (Slot patient);
   Termine werden pro Name gespeichert/gesucht (case-insensitive).
3. "Löschen" wird verstanden, gespeichert wird aber eine Absage (status=cancelled),
   nie physisch gelöscht.
4. Beim Vereinbaren wird das Datum vorgelesen UND mit "Ist das richtig?" bestätigt
   (ASR-Fehler abfangen).

## Dateien

- nlu.py      – Regex-Grammatik: Intents, Ja/Nein, Slots date/time/patient, Datum für TTS ausschreiben
- dialog.py   – DialogManager (FSM) ohne I/O; STATES, EDGES, DRAWN_EDGES für den Graphen
- store.py    – AppointmentStore: appointments.json als Liste von FHIR-Appointments
- asr.py      – Listener: Mikrofon → Silero-VAD → faster-whisper
- tts.py      – Speaker: Piper, Stimme einmal laden, Lautstärke-Hüllkurve für den Mund
- app.py      – Tkinter-GUI
- test_dialog.py – Gesprächstests ohne Audio (plain asserts, kein pytest), Option -v

Jede Datei bekommt einen Docstring mit Zweck und Begriffen. "Warum"-Kommentare direkt an
den Code. Keine weiteren Dokumentdateien.

## nlu.py

parse(text, today) -> NLUResult(text, intents:set, affirm, deny, date, time "HH:MM").
`from __future__ import annotations` verwenden (Feldnamen date/time verdecken sonst die Typen).
Text normalisieren: lower, Anführungszeichen/!?; entfernen.

Intents (alle passenden sammeln; Priorität entscheidet der Dialogmanager:
cancel > reschedule > book > lab):
- cancel_appointment: \b(absag|abzusag|stornier|lösch|loesch|streich|annullier|cancel)\w*
  | termin…nicht (wahrnehm|kommen) | (kann|werde) (den|meinen) termin nicht
  | trennbares Verb \bsag\w*\b.*\bab\b ("sagen Sie ihn ab")
- reschedule_appointment: termin…(änder|verschieb|verleg|umleg|umbuch|tausch) und umgekehrt,
  plus bare \b(verschieb|verleg|umbuch)\w* ("lieber verschieben")
- book_appointment: termin…(vereinbar|mach|buch|ausmach|hab|bekomm|reservier|eintrag|brauch|geben)
  und umgekehrt | (neue[nm]?|einen) termin | \bnoch (einen|ein|nen)\b ("ja, noch einen am 17.")
- lab_result_inquiry: labor|befund|blutwert|blutbild|testergebnis|untersuchungsergebnis|\bergebnis
- goodbye: tschüss, auf wiedersehen/wiederhören, "das war's", "das wäre alles", nichts (mehr|weiter), ende, auflegen
Ja/Nein: AFFIRM \b(ja|jawohl|jo|genau|richtig|korrekt|stimmt|gerne?|okay|ok|passt|einverstanden|bitte|sicher|natürlich)\b,
DENY \b(nein|nee|ne|nö|nicht|falsch|keine?n?|danke,? das war)\b. Kommt beides vor, gilt das zuletzt Gesagte.

Datum (Whisper liefert meist Ziffern, manchmal Wörter), in dieser Reihenfolge:
1. 12.12.2026 / 12.12. / 12.12 (nicht 12:30)
2. "12. Dezember (2026)", "12 Dezember", "zwölften Dezember", "einundzwanzigsten Januar"
   (Ordinalwörter 1–31 mit Endungen te/ten/ter/tem/tes/ste/sten…), Monatsnamen inkl. Jänner, Kurzformen
3. nur Tag mit Präposition: "am 16." / "den sechzehnten" / "zum 3." → nächstes Vorkommen
   (dieser Monat, wenn noch nicht vorbei, sonst nächster; Monate ohne diesen Tag überspringen).
   "um 16. Uhr" ist KEIN Datum.
4. übermorgen, morgen (nicht "guten Morgen"), heute, "in (einer|zwei|drei|vier|N) Woche(n)"
5. "(nächsten|kommenden) Montag" … → immer der nächste kommende Wochentag, nie heute
Ohne Jahr: nächstes Vorkommen ab heute (1. März am 8.12.2026 → 2027-03-01).
Uhrzeit: "10:30 Uhr", "10.30 Uhr", "10:30", "um 14 Uhr", "um 10 Uhr 30".
parse_name(text): Muster "mein name ist|ich heiße|hier ist|hier spricht|ich bin X";
Rückfall: ganze Antwort = Name (1–4 Wörter, nur Buchstaben/-/', Füllwörter ja/hallo/äh/
frau/herr entfernen, Großschreibung). Rückfall ablehnen, wenn Wörter wie ich, möchte,
termin, einen, bitte, was, wie, ist, nicht, mein … vorkommen ("Ich möchte einen Termin" ist kein Name).
say_date(d, time): für TTS ausgeschrieben, z. B. "Samstag, den zwölften Dezember um 10 Uhr 30";
Jahr nur nennen, wenn ≠ aktuelles Jahr. show_date(): "Fr 12.12.2026 10:30" für die Anzeige.

## store.py (FHIR Appointment, vereinfacht)

Eintrag: {"resourceType":"Appointment","id":uuid4,"status":"booked","start":"2026-12-15"
oder "2026-12-17T09:00:00","created":ISO,"description":"Telefonisch über lokalen
KI-Assistenten vereinbart","participant":[{"actor":{"display":Name},"status":"accepted"}]}.
- book(patient, day, time, replaces=None)
- reschedule(id, day, time): alt → status cancelled, cancellationReason.text
  "Vom Patienten telefonisch verschoben", cancellationDate; neu → booked mit
  "replaces":[{"reference":"Appointment/<alt-id>"}] (wie FHIR R5)
- cancel(id): status cancelled, cancellationReason.text "Vom Patienten telefonisch abgesagt"
- booked_for(patient), find(patient, day), day_of(a), time_of(a)
- Atomar schreiben (tmp-Datei + replace), Lock, listeners-Callbacks für die GUI.
- lab_report_status(patient) liefert immer "registered" (Demo: keine Befunde).
Datei appointments.json neben dem Code; per Konstruktor-Pfad änderbar (Tests, --store).

## dialog.py – Zustände (Anzeigename im Graphen)

GREETING "Begrüßung", GET_INTENT "Anliegen?", IDENTIFY "Name?", BOOK_DATE "Wunschdatum?",
BOOK_CONFIRM "Termin\nbestätigen", RESCHED_OLD "Welcher\nTermin?", RESCHED_NEW "Neues\nDatum?",
RESCHED_CONFIRM "Verschiebung\nbestätigen", CANCEL_OLD "Welcher Termin\nabsagen?",
CANCEL_CONFIRM "Absage\nbestätigen", LAB_RESULT "Labor-\nauskunft",
ANYTHING_ELSE "Sonst noch\netwas?", GOODBYE "Verab-\nschiedung", END "Ende".

API: start() -> [Sätze]; handle(text) -> [Sätze]; state; path (in diesem Zug durchlaufene
Kanten); last_nlu; ended. _go(state) prüft per assert, dass die Kante in EDGES liegt.
DRAWN_EDGES = Hauptpfade, die der Graph immer zeichnet; Abkürzungen (Name bekannt, Datum im
selben Satz, Auflegen von überall, Wechsel zwischen Ändern und Absagen) nur, wenn benutzt.
Von jedem Zustand außer GREETING/GOODBYE/END gibt es eine Kante nach GOODBYE.

Verhalten:
- Global: goodbye-Intent ohne weiteren Intent und ohne Datum → Verabschiedung → END.
- nomatch: 1. Mal "Entschuldigung, das habe ich nicht verstanden. " + Hilfe, 2. Mal
  "Das habe ich leider wieder nicht verstanden. " + Hilfe, 3. Mal "Leider kann ich Sie nicht
  verstehen. Bitte rufen Sie während der Sprechzeiten erneut an, dann hilft Ihnen das
  Praxisteam. Auf Wiederhören!" → END. Zähler wird bei jedem Zustandswechsel zurückgesetzt.
- Mixed initiative: Intent und Datum in einem Satz → Datumsfrage überspringen.
- Name nur einmal pro Gespräch erfragen.
- Wunschdatum ablehnen: Vergangenheit ("… liegt in der Vergangenheit. Bitte nennen Sie ein
  anderes Datum."), Sonntag ("Sonntags ist die Praxis geschlossen. Bitte nennen Sie einen
  anderen Tag."), am selben Tag schon ein Termin des Patienten ("Am … haben Sie bereits einen
  Termin. Bitte nennen Sie ein anderes Datum.") – außer es ist der Termin, der gerade verschoben wird.
- In Bestätigungszuständen: neues Datum im Satz ("Nein, lieber am Mittwoch") → neues Datum
  vorlesen und erneut bestätigen lassen.
- Termin vereinbaren: BOOK_DATE → BOOK_CONFIRM "Ich wiederhole: <Datum>. Ist das richtig?"
  → ja: speichern, "Ihr Termin am <Datum> ist eingetragen." → ANYTHING_ELSE;
  nein: "Welches Datum möchten Sie stattdessen?" → BOOK_DATE.
- Termin ändern: keine Termine → "Für <Name> ist derzeit kein Termin eingetragen." →
  ANYTHING_ELSE. Sonst RESCHED_OLD "Welchen Termin möchten Sie ändern? Nennen Sie mir bitte
  das Datum." + Liste ("Ich habe einen Termin für Sie: …" / "Ich habe N Termine für Sie: …; …
  und …."). Gefunden → "Ich habe Ihren Termin am … gefunden. Was ist Ihr neues Wunschdatum?"
  → RESCHED_NEW → RESCHED_CONFIRM "Ich verschiebe Ihren Termin vom … auf …. Ist das richtig?"
  → ja: "Erledigt. Ihr neuer Termin ist am …." Nicht gefunden: "Am … habe ich keinen Termin
  für Sie. <Liste> Welchen davon möchten Sie ändern?". Gleiches Datum wie alt: "Das ist
  derselbe Termin. Bitte nennen Sie ein anderes Datum."
- Termin absagen: keine Termine → wie oben. Genau ein Termin → direkt CANCEL_CONFIRM
  "Ihr Termin am …. Soll ich ihn absagen?". Mehrere → CANCEL_OLD "Welchen Termin möchten Sie
  absagen? …" + Liste. ja → "Ihr Termin am … ist abgesagt."; nein → "Gut, Ihr Termin am …
  bleibt bestehen." → ANYTHING_ELSE.
- Wechsel: in RESCHED_OLD/NEW/CONFIRM mit cancel-Intent → absagen (Termin schon gefunden →
  direkt bestätigen; nur ein Termin → direkt bestätigen). In CANCEL_OLD/CANCEL_CONFIRM mit
  reschedule-Intent → verschieben ("Gerne. Auf welches Datum möchten Sie den Termin verschieben?").
- "Welcher Termin?" + "ja", wenn nur ein Termin genannt wurde → dieser Termin.
- Laborauskunft: "Für <Name> liegen noch keine Laborergebnisse vor. Sobald sie da sind,
  können Sie gerne wieder anrufen." → ANYTHING_ELSE.
- ANYTHING_ELSE: "Kann ich sonst noch etwas für Sie tun?"; Intent → direkt routen;
  nein → "Vielen Dank für Ihren Anruf, <Name>. Auf Wiederhören!" → END;
  ja ohne Anliegen → GET_INTENT "Was kann ich für Sie tun?".
- IDENTIFY-Prompt: "Gerne. Damit ich Sie zuordnen kann, nennen Sie mir bitte Ihren Vor- und
  Nachnamen."; danach "Danke, <Name>." + nächster Schritt.

Begrüßung (wörtlich): "Guten Tag! Hier spricht der lokale KI-Assistent Ihrer Praxis. Ich
laufe vollständig auf einem Rechner in der Praxis, Ihre Daten verlassen das Haus nicht. Ich
kann Termine vereinbaren, ändern oder absagen, oder Ihnen sagen, ob Ihre Laborergebnisse
vorliegen. Wie kann ich Ihnen helfen?"
Hilfe: "Sie können zum Beispiel sagen: Ich möchte einen Termin vereinbaren, ich möchte einen
Termin ändern, ich möchte einen Termin absagen, oder: ich möchte mein Laborergebnis erfahren."

## asr.py (aus dem Whisper-Live-Skript)

16 kHz mono float32, 100-ms-Blöcke über sounddevice.InputStream. Alle 0,3 s Silero-VAD
(faster_whisper.vad.get_speech_timestamps, VadOptions threshold 0.5, min_silence 800 ms,
speech_pad 200 ms) auf dem Puffer; ohne Sprache Puffer auf 1 s kürzen. Satzende nach
Sprechpause oder > 20 s → transkribieren (beam 5); Zwischenstand jede Sekunde (beam 1).
WhisperModel(model, device="cpu", compute_type="int8"), erst local_files_only=True, bei
Fehler herunterladen. transcribe mit language="de", temperature=0.0 (WICHTIG: mit dem
Standard-Temperature-Fallback dauerte ein 1-s-Satz 3,1 s statt 0,85 s, gleicher Text),
condition_on_previous_text=False, without_timestamps=True, initial_prompt mit Fachwörtern
("Telefonat mit der Arztpraxis. Ich möchte einen Termin vereinbaren. Ich möchte meinen
Termin ändern. Laborergebnis. Am 15. Dezember. Nächsten Montag.").
Typische Whisper-Halluzinationen verwerfen (Untertitel, ZDF, "Vielen Dank fürs Zuschauen",
abonniert, Copyright, SWR, "bis zum nächsten Mal").
Halbduplex: pause()/resume(); beim Pausieren Audio verwerfen, bei resume Queue leeren und
Puffer zurücksetzen. Callbacks on_final, on_partial, on_level (dBFS), on_busy.

## tts.py

piper_tts.PiperVoice.load(<voice>.onnx) einmal; synthesize(text, syn_config=SynthesisConfig
(length_scale=1/rate)) → audio_float_array der Chunks; Wiedergabe sd.play + sd.wait.
Standardstimme de_DE-thorsten-medium.onnx, gesucht in ~/.greetmate/piper_voices,
~/.local/share/piper, ./voices. Hüllkurve: RMS je 40 ms, normiert 0..1; level() liefert den
aktuellen Wert für die Mundbewegung. Ohne TTS (--no-tts): min(0.02*len(text), 2) s warten.
Datumsangaben vorher selbst ausschreiben (nlu.say_date), nicht Piper überlassen.

## app.py – GUI (Tkinter, ttk-Theme clam, 1280×820)

Links (Spalte): Titel "Lokaler KI-Assistent", Unterzeile "offline · Whisper · Piper ·
Regex-Grammatik"; Avatar-Canvas 280×280 (runder Kopf, blinzelnde Augen, Headset-Bügel mit
Mikrofon; Ring-Farbe nach Zustand: bereit grau #9aa5b1, hört zu grün #2f9e44, denkt nach
orange #f08c00 mit Augen nach oben und drei laufenden Punkten, spricht blau #2b6cb0 mit Mund,
dessen Höhe der TTS-Lautstärke folgt; Ring pulsiert beim Zuhören/Denken); Statustext;
Mikrofon-Pegelbalken (−70 … −10 dB) mit dB-Zahl; Whisper-Zwischenstand; Buttons
"Anruf starten" (ohne Emoji – Tk rendert es nicht) und "Auflegen"; Treeview
"Termine (appointments.json)" mit Spalten Termin (140) / Patient (115) / Status (75):
gebucht / verschoben / abgesagt (aus cancellationReason), abgesagte grau; aktualisiert sich
über die Store-Listener.
Rechts: Zustandsgraph (Canvas, weiß) oben, darunter Gesprächsverlauf (Text, 13 Zeilen:
"🤖 Assistent: …" blau, "👤 Anrufer: …" fett, graue Kleinzeile "NLU: … · ALT → NEU") und
Eingabefeld "Statt sprechen tippen:" + "Senden".
Graph: Knoten 118×42 (END 70 breit), Positionen als Bruchteil der Canvasgröße:
GREETING (.50,.06), GET_INTENT (.50,.19), IDENTIFY (.50,.32), BOOK_DATE (.12,.47),
RESCHED_OLD (.37,.47), CANCEL_OLD (.62,.47), LAB_RESULT (.86,.47), BOOK_CONFIRM (.12,.64),
RESCHED_NEW (.37,.60), RESCHED_CONFIRM (.37,.73), CANCEL_CONFIRM (.62,.62),
ANYTHING_ELSE (.50,.88), GOODBYE (.74,.88), END (.92,.88).
Umwege: ANYTHING_ELSE→GET_INTENT über (.02,.88),(.02,.19); GET_INTENT→GOODBYE über
(.98,.19),(.98,.78),(.74,.78). Linien am Boxrand abschneiden, Pfeilspitzen. Hin- und
Rückkante (z. B. BOOK_DATE↔BOOK_CONFIRM) parallel um ±6 px versetzt – Normale aus dem
sortierten Punktpaar berechnen, sonst liegen beide übereinander. Aktueller Knoten blau
gefüllt, besuchte hellblau (#dce8f7), Kanten des letzten Zugs orange (#e8590c, dick),
nicht gezeichnete Abkürzungen gestrichelt orange. Legende unten links.
Threads: Modell-Laden im Hintergrund; Dialog-Thread verarbeitet Ereignisse (call,
utterance, hangup); Tk-Updates nur über eine Queue mit root.after(50). Fertige Äußerung →
Listener sofort pausieren → Dialog → alle Sätze sprechen → 0,25 s warten (Nachhall) →
Listener fortsetzen (außer Gespräch beendet).
Optionen: -M/--model (small), -d/--device, --voice, --rate, --pause (0.8), --no-mic,
--no-tts, --autostart, --store <datei>, --feed <datei> (Testmodus: Anrufersätze zeilenweise
einspeisen, je 1 s nach jedem Assistentenzug).

## Tests

test_dialog.py mit festem Datum TODAY = date(2026, 12, 8) (Dienstag) und Termindatei im
tempfile-Verzeichnis. Siehe Abnahmefälle unten; alle müssen grün sein. Danach die GUI mit
--no-mic --no-tts --autostart --feed … --store /tmp/... starten und prüfen.
````

---

## Teil C – Abnahme (muss mit dem Neuaufbau identisch durchlaufen)

Festes Datum: Dienstag, 08.12.2026. Format: Eingabe → erwarteter Zustand danach.

**NLU-Einzelfälle**

| Eingabe | Erwartet |
|---|---|
| „am 12. Dezember“, „Am zwölften Dezember bitte“ | 2026-12-12 |
| „den einundzwanzigsten Januar“ | 2027-01-21 |
| „15.12.“ | 2026-12-15 |
| „am 3.1.2027 um 10:30 Uhr“ | 2027-01-03, 10:30 |
| „nächsten Montag“ / „Dienstag“ | 2026-12-14 / 2026-12-15 (nie heute) |
| „morgen früh“ / „übermorgen“ / „in zwei Wochen“ | 12-09 / 12-10 / 12-22 |
| „am 1. März“ | 2027-03-01 |
| „den 16.“ / „am fünften“ | 2026-12-16 / 2027-01-05 |
| „Guten Morgen“, „um 16. Uhr“ | kein Datum |
| „um 14 Uhr“ | 14:00 |
| „Kann ich den Termin verschieben?“ | nur reschedule_appointment |
| „Können Sie den Termin löschen?“, „Ich kann den Termin nicht wahrnehmen“, „Bitte stornieren“ | cancel_appointment |
| „Ja, nein, doch nicht.“ | deny |
| „Ich möchte einen Termin“ als Name | kein Name |
| say_date(2026-12-12, "10:30") | „Samstag, den zwölften Dezember um 10 Uhr 30“ |
| say_date(2027-01-21) | „Donnerstag, den einundzwanzigsten Januar 2027“ |

**Gespräch 1 – vereinbaren, verschieben, Labor**
Ich möchte einen Termin vereinbaren → IDENTIFY · Mein Name ist Max Mustermann → BOOK_DATE ·
Am 15. Dezember → BOOK_CONFIRM · Ja → ANYTHING_ELSE · Ja, ich möchte einen Termin ändern →
RESCHED_OLD · Am 16. Dezember → RESCHED_OLD (nicht gefunden) · Den 15. Dezember → RESCHED_NEW ·
Am 17. Dezember um 9 Uhr → RESCHED_CONFIRM · Nein → RESCHED_NEW · 18.12. → RESCHED_CONFIRM ·
Ja, bitte → ANYTHING_ELSE · Ich möchte mein Laborergebnis erfahren → ANYTHING_ELSE ·
Nein, danke → END.
Datei: 2026-12-15 cancelled, 2026-12-18 booked mit replaces → alte id.

**Gespräch 2 – Fehlerfälle, mixed initiative**
Ich will am 1.12.2026 einen Termin machen → IDENTIFY · Erika Musterfrau → BOOK_DATE
(Vergangenheit) · Sonntag → BOOK_DATE (geschlossen) · Montag um 14 Uhr → BOOK_CONFIRM ·
Nein, lieber am Mittwoch → BOOK_CONFIRM (09.12.) · Ja → ANYTHING_ELSE · Ja → GET_INTENT ·
Termin verschieben → RESCHED_OLD · Mittwoch → RESCHED_NEW · Mittwoch → RESCHED_NEW
(derselbe) · Tschüss → END. Datei: nur 2026-12-09.

**Gespräch 3 – nomatch und Persistenz**
Blabla → GET_INTENT · Hm → GET_INTENT · Was? → END.
Neues Gespräch: Termin vereinbaren / Max Mustermann / am 21.12. / Ja / Nein → END.
Neuer DialogManager, gleiche Datei: „Ich möchte meinen Termin am 21.12. verschieben“ →
IDENTIFY · „max mustermann“ → RESCHED_NEW. Leere Datei: „Termin ändern“ / „Otto Normal“ →
ANYTHING_ELSE.

**Gespräch 4 – absagen**
Termin vereinbaren / Max Mustermann / am 15.12. / ja → ANYTHING_ELSE · Ja, noch einen am
17.12. um 9 Uhr → BOOK_CONFIRM · ja → ANYTHING_ELSE · Ich möchte einen Termin absagen →
CANCEL_OLD · den 16. → CANCEL_OLD · den 15. Dezember → CANCEL_CONFIRM · Ja → ANYTHING_ELSE ·
Ich möchte meinen Termin löschen → CANCEL_CONFIRM (nur noch einer) · Nein → ANYTHING_ELSE ·
Nein danke → END. Datei: 15.12. cancelled („Vom Patienten telefonisch abgesagt“),
17.12. 09:00 booked.
Gleiche Datei, neues Gespräch: Ich möchte meinen Termin ändern → IDENTIFY · Max Mustermann
→ RESCHED_OLD · 17.12. → RESCHED_NEW · Ach, sagen Sie ihn lieber ab → CANCEL_CONFIRM · ja →
ANYTHING_ELSE · Termin vereinbaren → BOOK_DATE · 21.12. → BOOK_CONFIRM · ja → ANYTHING_ELSE ·
Den Termin am 21.12. absagen → CANCEL_CONFIRM · Nein, lieber verschieben → RESCHED_NEW ·
22.12. → RESCHED_CONFIRM · ja → ANYTHING_ELSE · tschüss → END. Gebucht: nur 2026-12-22.

**Gespräch 5 – nur ein Termin**
… 15.12. gebucht · Ich möchte meinen Termin ändern → RESCHED_OLD · Ach, sagen Sie ihn lieber
ab → CANCEL_CONFIRM · ja → ANYTHING_ELSE · nein → END.
… 15.12. gebucht · Termin verschieben → RESCHED_OLD · ja → RESCHED_NEW · am 16.12. →
RESCHED_CONFIRM · ja → ANYTHING_ELSE · nein → END.

**Sprachkette (optional, ohne Mikrofon):** Sätze mit der Stimme kerstin-low synthetisieren,
auf 16 kHz umrechnen, mit `Listener.transcribe` erkennen. Referenz: alle 8 Sätze korrekt
(„Am fünfzehnten Dezember um zehn Uhr.“ → „Am 15. Dezember um 10 Uhr.“ → 2026-12-15 10:00),
≈ 1 s pro Äußerung auf CPU.
