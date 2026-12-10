# Sprachdemos

Demo verfügbarer Technologien, die lokal laufen und mit denen man einen virtuellen
Assistenten (Sprachdialogsystem) aufbauen kann: Spracherkennung, Sprachverstehen,
Dialogsteuerung, Sprachausgabe und was dazwischen liegt.

37 kleine, eigenständige Python-Skripte, gesammelt in einem Demo-Browser mit Beschreibung,
Quelltext und Ausgabe. Alles rechnet auf der CPU, ohne Cloud-Dienst; nur Pakete und Modelle
werden einmalig heruntergeladen. Sprache der Demos ist Deutsch, Beispiele sind ein
Telefonassistent für eine Arztpraxis und ein Sprechtrainer für Kinder.

## Installation und Start

Getestet unter Ubuntu 24.04 mit Python 3.12.

```bash
sudo apt install python3-venv python3-tk libportaudio2 cmake g++
git clone https://github.com/vheinitz/sprachdemos.git
cd sprachdemos
./install.sh          # Pakete und alle Modelle, ca. 7,3 GB
./start.sh
```

`./install.sh --basis` lädt nur die kleineren Modelle (ca. 1,5 GB), `--ohne-modelle` gar keine.
Was fehlt, lädt die jeweilige Demo beim ersten Aufruf; Piper-Stimmen müssen vorher da sein.

Die Demos laufen auch einzeln, z. B. `.venv/bin/python demos/a1_asr_whisper.py`. Ein Mikrofon
ist nicht nötig: Testaufnahmen erzeugt Piper. Wo es sinnvoll ist, schaltet `--mic` (im Browser
das Häkchen „mit Mikrofon“) auf die eigene Stimme um.

## Wie ein Sprachassistent aufgebaut ist

```
Mikrofon → VAD → ASR → NLU → Dialogmanager → TTS → Lautsprecher
```

| Stufe | Aufgabe |
|---|---|
| VAD (Voice Activity Detection) | erkennt, wann jemand spricht und wann die Äußerung zu Ende ist |
| ASR (Automatic Speech Recognition) | macht aus Sprache Text |
| NLU (Natural Language Understanding) | findet im Text die Absicht (Intent) und die Angaben dazu (Slots, z. B. ein Datum) |
| Dialogmanager | entscheidet, was als Nächstes gefragt, bestätigt oder getan wird |
| TTS (Text to Speech) | spricht die Antwort |

## Technologien

| Technologie | Was es ist | Wozu im Assistenten |
|---|---|---|
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | OpenAIs Whisper auf der schnellen CTranslate2-Laufzeit | freie Spracherkennung, mehrere Modellgrößen |
| [Vosk](https://alphacephei.com/vosk/) | kleiner, streamingfähiger Erkenner auf Kaldi-Basis | Erkennung gegen eine Liste erlaubter Phrasen, auch auf schwacher Hardware |
| [Silero VAD](https://github.com/snakers4/silero-vad) | sehr kleines neuronales Netz, in faster-whisper enthalten | Sprachbeginn und Sprachende finden |
| [Piper](https://github.com/rhasspy/piper) | neuronale Sprachausgabe (VITS als ONNX) | Antworten sprechen, Testaufnahmen erzeugen |
| Reguläre Ausdrücke | handgeschriebene Regeln | Datum, Uhrzeit, feste Formulierungen; nachvollziehbar, kein Training |
| [scikit-learn](https://scikit-learn.org/) | TF-IDF und logistische Regression | kleinster lernender Intent-Klassifikator |
| [fastText](https://fasttext.cc/) | Textklassifikator mit Wortteilen | Intents, robuster gegen Schreib- und Erkennungsfehler |
| [sentence-transformers](https://www.sbert.net/) (MiniLM) | Sätze als Vektoren | Umformulierungen über die Bedeutung erkennen |
| [SetFit](https://github.com/huggingface/setfit) | Nachtraining von Satz-Embeddings | Intents mit wenigen Beispielen lernen |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) mit Qwen2.5-1.5B | kleines Sprachmodell (LLM), Ausgabe per GBNF-Grammatik erzwungen | Intent und Slots als gültiges JSON, ohne Training |
| FSM, Statechart, [SCXML](https://www.w3.org/TR/scxml/) | Zustandsautomaten, flach und hierarchisch; SCXML ist der W3C-Standard dafür | Gesprächsablauf festlegen und prüfen |
| [SRGS](https://www.w3.org/TR/speech-grammar/) / [SISR](https://www.w3.org/TR/semantic-interpretation/) | W3C-Standards für Sprachgrammatiken und deren Bedeutung | klassische Telefondialoge mit festem Wortschatz |
| [openSMILE](https://github.com/audeering/opensmile) | akustische Merkmale (eGeMAPS) | Tonhöhe, Lautheit, Stimmqualität, Sprechtempo messen |
| wav2vec 2.0 | vortrainiertes Sprachmodell für Audio | Laute erkennen, Emotion sowie Alter/Geschlecht schätzen |
| [PyAV](https://pyav.org/) | FFmpeg für Python | Telefoncodecs simulieren |

## Die Demos

Die Nummern entsprechen den Gruppen im Demo-Browser, die Skripte liegen in `demos/`.

### 1 Architektur: ASR → NLU → Dialog → TTS

Die Grundbausteine einzeln.

| Demo | Wozu |
|---|---|
| ASR: faster-whisper (`a1_asr_whisper`) | vergleicht die Modelle tiny, base und small und zeigt, wie sicher sich Whisper ist |
| VAD: Silero, Endpointing (`a1_vad_silero`) | zeigt mit Reglern, ab welcher Pause ein Satz als beendet gilt und wann er zerschnitten wird |
| TTS: Piper (`a1_tts_piper`) | Stimmen und Tempo ausprobieren, Rechenzeit messen |
| NLU: Regex-Intents und Slots (`a1_nlu_regex`) | regelbasiertes Verstehen samt typischer Fehler |
| Dialogmanager: FSM mit Graph (`a1_fsm_dialog`) | Gespräch als endlicher Automat, der aktuelle Zustand ist im Graphen sichtbar |

### 2 Skalierung des Dialogmanagers

Was tun, wenn der Automat zu groß wird?

| Demo | Wozu |
|---|---|
| Kanten zählen (`a2_explosion`) | rechnet vor, wie schnell ein flacher Automat unübersichtlich wird |
| Statechart (`a2_statechart`) | hierarchische Zustände: „Hilfe“ und „Auflegen“ nur einmal definieren |
| SCXML-Interpreter (`a2_scxml`) | Dialog als standardisiertes XML-Dokument statt als Code |
| Form/Slot-Filling (`a2_slotfilling`) | Dialog als Formular: gefragt wird nur, was noch fehlt |

### 3 Kleine lokale Modelle für die NLU

Fünf Wege, eine Absicht zu erkennen, vom KB-Modell bis zum LLM.

| Demo | Wozu |
|---|---|
| TF-IDF + logistische Regression (`a3_tfidf_logreg`) | trainiert in Sekundenbruchteilen und zeigt, woran das Modell Intents erkennt |
| fastText (`a3_fasttext`) | Genauigkeit und Modellgröße vor und nach der Quantisierung |
| Satz-Embeddings: MiniLM (`a3_embeddings_minilm`) | was Bedeutungsvektoren ohne Training leisten und was nicht |
| SetFit few-shot (`a3_setfit`) | Training mit nur 8 Beispielen je Intent |
| Kleines LLM + GBNF-Grammatik (`a3_llm_gbnf`) | Ausgabe mit und ohne erzwungene Grammatik, Rechenzeit je Satz |

### 4 Trainingsdaten synthetisieren

Für den Anfang ohne echte Gesprächsdaten.

| Demo | Wozu |
|---|---|
| Template-Generator (`a4_templates`) | macht aus wenigen Satzmustern Hunderte beschriftete Sätze |
| Augmentierung (`a4_augment`) | baut Füllwörter, Stottern und Verhörer ein und misst, ob das Training davon profitiert |

### 5 Grammatik in der Erkennung vs. Freitext

Wie viel Vorwissen gibt man dem Erkenner mit?

| Demo | Wozu |
|---|---|
| SRGS-Grammatik mit SISR-Tags (`a5_srgs`) | strenge Grammatik auf Textebene: Passendes wird gedeutet, alles andere verworfen |
| Vosk: frei vs. Phrasenliste (`a5_vosk_grammar`) | dieselbe Aufnahme mit und ohne Liste erlaubter Antworten |
| Whisper: initial_prompt und hotwords (`a5_initial_prompt`) | weicher Kontext als Mittelweg |

### 6 Paralinguistik

Was die Stimme neben den Worten verrät. Nur zur Veranschaulichung, keine Diagnose.

| Demo | Wozu |
|---|---|
| openSMILE eGeMAPS (`a6_egemaps`) | Tonhöhe, Lautheit, Stimmqualität und Rhythmus als Zahlen |
| Alter/Geschlecht (`a6_alter_geschlecht`) | Schätzung aus der Stimme mit wav2vec2 |
| Emotion (`a6_emotion`) | arousal, dominance und valence statt fester Gefühlsnamen |

### 7 Adaptive Erkennung

Mit Unsicherheit und unterschiedlichen Sprechweisen umgehen.

| Demo | Wozu |
|---|---|
| Konfidenz → Bestätigungsstrategie (`a7_konfidenz`) | entscheidet zwischen Weitermachen, Nachfragen und Wiederholenlassen |
| Adaptive Endpointing-Pause (`a7_adaptive_pause`) | wartet bei langsam Sprechenden länger |
| Kaskade (`a7_kaskade`) | nimmt das große Modell nur, wenn das kleine unsicher ist |
| ROVER (`a7_rover`) | lässt mehrere Modelle Wort für Wort abstimmen |

### 8 Prototyp für die Praxis

| Demo | Wozu |
|---|---|
| Telefonassistent Arztpraxis (`a8_termin_prototyp`) | vollständiger Prototyp aus [archive/termin](archive/termin): Termine vereinbaren, ändern, absagen |
| Telefonkanal (`a8_telefonkanal`) | simuliert Codecs, Paketverlust und Rauschen, zum Anhören und mit Wortfehlerrate |

### 9 Sprechtrainer

Bausteine für Übungen mit Kindern, die Zeit zum Antworten brauchen.

| Demo | Wozu |
|---|---|
| Prompt-Hierarchie (`a9_prompt_hierarchie`) | gestufte Hilfen: wiederholen, Anlaut, Auswahl, vorsprechen |
| Antwortlatenz (`a9_antwortlatenz`) | misst die Zeit bis zum Antwortbeginn als Maß für Fortschritt |
| Phoneme + Goodness of Pronunciation (`a9_phoneme_gop`) | bewertet die Aussprache Laut für Laut |

### K Kombinationen

Die Bausteine im Zusammenspiel.

| Demo | Wozu |
|---|---|
| Mini-Sprechtrainer (`k_mini_sprechtrainer`) | die ganze Kette als kleine Übungs-App |
| Sprachkette (`k_sprachkette`) | Mini-Telefonassistent mit Zeitmessung je Stufe |
| Telefonkanal-Matrix (`k_telefon_matrix`) | welche Leitungsstörung welche Angabe verfälscht |
| TTS → ASR-Schleife (`k_tts_asr_schleife`) | erzeugt Trainingsdaten mit echten Erkennungsfehlern |
| NLU-Vergleich (`k_nlu_vergleich`) | Genauigkeit, Größe und Geschwindigkeit der Verfahren in einer Tabelle |
| Hybrid (`k_hybrid`) | Modell für die Absicht, Regeln für das Datum, Automat für den Ablauf |

## Lizenz

Der Code steht unter [0BSD](LICENSE): nutzen, ändern und weitergeben für jeden Zweck, auch ohne
Namensnennung. Das gilt nicht für die Pakete und Modelle, die `install.sh` lädt. Sie haben
eigene Lizenzen. Wer darauf ein Produkt aufbauen will, sollte vor allem auf diese achten:

- **Piper** (`piper-tts`): GPL-3.0-or-later
- **openSMILE**: audEERING Research License, im Wesentlichen nur nicht-kommerziell
- **audEERING-Modelle** (Emotion, Alter/Geschlecht): CC BY-NC-SA 4.0, nur nicht-kommerziell

---

Stand 10.12.2026, geschrieben von Claude Code im Auftrag: „Demo verfügbarer technologien die lokal
laufen und die man zum aufbauen eines virtuellen assistenten nutzen könnte“.
