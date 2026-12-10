"""Kleine LLM als NLU: Intent + Slots als JSON, erzwungen durch eine GBNF-Grammatik.

Ein 1,5-Mrd.-Parameter-Modell (Qwen2.5-1.5B-Instruct, 4-Bit-quantisiert, ~1,1 GB) läuft
über llama.cpp auf der CPU. Statt frei zu antworten, darf es nur Token erzeugen, die zur
Grammatik passen (constrained decoding): Bei jedem Schritt maskiert llama.cpp alle Token,
die das JSON-Schema verletzen würden. Ergebnis: IMMER gültiges JSON mit erlaubten
Intent-Namen und Datumsformat – kein Nachparsen, keine „Ich bin ein KI-Modell“-Antworten.

Grundsatz aus der Wissenskarte: Das Modell klassifiziert nur. Ob das Datum gültig ist und
was der Dialog als Nächstes tut, entscheidet weiter der Code (FSM).

Ohne llama-cpp-python: Rückfall auf einen laufenden Ollama-Server (format = JSON-Schema;
Ollama übersetzt das intern ebenfalls in eine Grammatik).
"""
META = {
    "title": "Kleine LLM + GBNF-Grammatik (llama.cpp)",
    "group": 3, "order": 5,
    "summary": "Qwen2.5-1.5B-Instruct (Q4_K_M) über llama.cpp extrahiert Intent, Datum und Uhrzeit als "
               "JSON. Eine GBNF-Grammatik (im Code sichtbar) erzwingt gültige Ausgaben. Gezeigt: Ausgabe "
               "mit und ohne Grammatik, Latenz pro Satz auf der CPU, Accuracy auf dem schweren Testset "
               "(Teilmenge). Mit Argument eigener Satz, z. B.: Ich kann am Freitag nicht",
    "technik": ["LLM", "llama.cpp", "GGUF", "Q4_K_M", "GBNF", "constrained decoding", "structured output",
                "few-shot prompting"],
    "links": [("llama.cpp (GitHub)", "https://github.com/ggml-org/llama.cpp"),
              ("GBNF-Grammatiken (llama.cpp)", "https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md"),
              ("llama-cpp-python", "https://github.com/abetlen/llama-cpp-python"),
              ("Qwen2.5-1.5B-Instruct-GGUF", "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF")],
    "search": ["Ollama structured outputs", "QLoRA fine-tuning small LLM"],
    "requires": ["llama_cpp"],
    "download": "qwen2.5-1.5b-instruct-q4_k_m.gguf ~1,1 GB nach ~/.cache/huggingface",
}

import json
import os
import sys
import time
from datetime import date

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")   # Download über Python-HTTP (mit IPv4-Workaround)

import common  # noqa: F401
import _ipv4  # noqa: F401  (IPv6 hier nicht geroutet, siehe _ipv4.py)
from common import say
import _nlu_data as D

REPO, FILE = "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"
TODAY = date(2026, 12, 8)          # fest wie in den Tests des Prototyps (Dienstag)

# GBNF: Grammatik in BNF-Schreibweise. Jede Regel „name ::= ...“; Literale in Anführungszeichen,
# [0-9] Zeichenklassen, | Alternativen. root ist der Startpunkt.
GBNF = r'''
root   ::= "{" ws "\"intent\":" ws intent "," ws "\"date\":" ws date "," ws "\"time\":" ws time ws "}"
intent ::= "\"book\"" | "\"reschedule\"" | "\"cancel\"" | "\"lab\"" | "\"goodbye\"" | "\"affirm\"" | "\"deny\"" | "\"other\""
date   ::= "null" | "\"" [0-9] [0-9] [0-9] [0-9] "-" [0-1] [0-9] "-" [0-3] [0-9] "\""
time   ::= "null" | "\"" [0-2] [0-9] ":" [0-5] [0-9] "\""
ws     ::= [ ]?
'''

SYSTEM = f"""Du bist die Sprachverstehens-Komponente eines Telefonassistenten einer Arztpraxis.
Heute ist Dienstag, der {TODAY.isoformat()}. Bestimme für die Äußerung des Anrufers:
intent: book (Termin vereinbaren), reschedule (verschieben/ändern), cancel (absagen),
lab (Laborergebnis/Befund), goodbye (Verabschiedung), affirm (Zustimmung/ja),
deny (Ablehnung/nein), other (nichts davon).
date: genanntes Datum als JJJJ-MM-TT oder null. time: Uhrzeit als HH:MM oder null.
Antworte nur mit JSON."""

FEWSHOT = [("Ich hätte gern einen Termin am 15. Dezember um 10 Uhr",
            '{"intent": "book", "date": "2026-12-15", "time": "10:00"}'),
           ("Nein, das stimmt nicht", '{"intent": "deny", "date": null, "time": null}')]


def messages(text):
    m = [{"role": "system", "content": SYSTEM}]
    for u, a in FEWSHOT:
        m += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return m + [{"role": "user", "content": text}]


def run_llama():
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama, LlamaGrammar
    say(f"Modell: {REPO}/{FILE}")
    path = hf_hub_download(REPO, FILE)
    say(f"  Datei {os.path.getsize(path) / 1e9:.2f} GB · Laden …")
    t = time.perf_counter()
    llm = Llama(model_path=path, n_ctx=1024, n_threads=min(8, os.cpu_count() or 4), verbose=False, seed=0)
    say(f"  geladen in {time.perf_counter() - t:.1f} s\n")
    grammar = LlamaGrammar.from_string(GBNF, verbose=False)

    def ask(text, use_grammar=True):
        t = time.perf_counter()
        r = llm.create_chat_completion(messages(text), temperature=0.0, max_tokens=60,
                                       grammar=grammar if use_grammar else None)
        return r["choices"][0]["message"]["content"].strip(), time.perf_counter() - t

    return ask


def run_ollama():
    import urllib.request
    model = os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b")
    schema = {"type": "object", "required": ["intent", "date", "time"], "properties": {
        "intent": {"enum": D.INTENTS + ["other"]},
        "date": {"type": ["string", "null"]}, "time": {"type": ["string", "null"]}}}

    def ask(text, use_grammar=True):
        body = {"model": model, "messages": messages(text), "stream": False, "options": {"temperature": 0}}
        if use_grammar:
            body["format"] = schema
        req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t = time.perf_counter()
        r = json.load(urllib.request.urlopen(req, timeout=120))
        return r["message"]["content"].strip(), time.perf_counter() - t

    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
    except Exception:
        say("llama-cpp-python fehlt und kein Ollama-Server erreichbar.")
        say("  Entweder: .venv/bin/pip install llama-cpp-python")
        say(f"  oder:     ~/.local/ollama/bin/ollama serve  und  ollama pull {model}")
        sys.exit(2)
    say(f"Rückfall: Ollama mit Modell {model} (JSON-Schema statt GBNF)\n")
    return ask


try:
    import llama_cpp  # noqa: F401
    ask = run_llama()
except ImportError:
    ask = run_ollama()

say("GBNF-Grammatik:" + GBNF)

own = " ".join(a for a in sys.argv[1:] if not a.startswith("-"))
if own:
    out, dt = ask(own)
    say(f"„{own}“\n  -> {out}   ({dt:.2f} s)")
    sys.exit(0)

probe = "Äh ja, ich kann am Freitag leider doch nicht"
say("Ohne Grammatik (freie Generierung):")
out, dt = ask(probe, use_grammar=False)
say(f"  „{probe}“\n  -> {out}   ({dt:.2f} s)")
say("Mit Grammatik:")
out, dt = ask(probe)
say(f"  -> {out}   ({dt:.2f} s)\n")

# Teilmenge des Testsets (jeder zweite Satz), damit die Demo in ~1 min durchläuft
subset = D.TEST[::2]
say(f"Testset-Teilmenge ({len(subset)} Sätze):")
ok, times = 0, []
for text, gold in subset:
    out, dt = ask(text)
    times.append(dt)
    r = json.loads(out)                 # mit Grammatik immer gültig – deshalb kein try/except
    hit = r["intent"] == gold
    ok += hit
    say(f"  {'ok ' if hit else 'FALSCH'} {dt:4.2f}s  „{text}“ -> {r['intent']}"
        + (f" (soll {gold})" if not hit else "") + (f", date={r['date']}" if r["date"] else "")
        + (f", time={r['time']}" if r["time"] else ""))
say(f"\nAccuracy {ok / len(subset):.0%} · Latenz Median {sorted(times)[len(times) // 2]:.2f} s/Satz (CPU)")
say("Lesart: Versteht freie Formulierungen ohne Training und liefert Slots gleich mit, kostet aber "
    "~1 GB und rund eine Sekunde pro Äußerung. Die Grammatik garantiert nur die FORM, nicht den Inhalt: "
    "Kleine Modelle übernehmen gern das Datum aus dem Few-Shot-Beispiel (2026-12-15 10:00) in Sätze ganz "
    "ohne Datum und rechnen Wochentage falsch (Freitag nach dem 08.12. ist der 11.12.). Deshalb: Slots "
    "nur übernehmen, wenn die Regex sie im Text bestätigt – Modell für den Intent, Code für die Fakten.")
