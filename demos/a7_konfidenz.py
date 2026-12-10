"""Konfidenzsignale → Bestätigungsstrategie (adaptive Erkennung, Wissenskarte Ast 7).

Whisper liefert ohne Zusatzaufwand Signale, wie sicher es sich ist:
  avg_logprob     – mittlere Log-Wahrscheinlichkeit der Tokens eines Segments (0 = sicher)
  no_speech_prob  – Wahrscheinlichkeit, dass gar keine Sprache vorliegt
  Wort-probability – je Wort (word_timestamps=True)
Dazu kommen Signale aus dem Audio selbst: Sprechtempo (Wörter pro Sekunde reiner
Sprechzeit aus den VAD-Segmenten), Pegel und eine grobe SNR-Schätzung (Sprache vs. Pausen).

Aus diesen Werten wählt ein Dialogsystem die Bestätigungsstrategie (confirmation strategy):
  hoch    → implizit bestätigen  („Gut, am Freitag. …“)
  mittel  → explizit nachfragen  („Habe ich richtig verstanden: …?“)
  niedrig → wiederholen lassen   („Können Sie das bitte noch einmal sagen?“)
Die Schwellen sind sichtbar im Code und lassen sich über Argumente ändern.
"""
META = {
    "title": "Konfidenz → Bestätigungsstrategie",
    "group": 7, "order": 1,
    "summary": "Transkribiert mehrere Aufnahmen (klar, stockend, Einzelwort) und zeigt avg_logprob, "
               "no_speech_prob, das unsicherste Wort, Sprechtempo aus der VAD und eine SNR-Schätzung. "
               "Daraus wird je Aufnahme die Bestätigungsstrategie gewählt: implizit / „Habe ich richtig "
               "verstanden …?“ / Wiederholung. Schwellen sind im Code und per Argument einstellbar.",
    "technik": ["avg_logprob", "no_speech_prob", "word probability", "Sprechtempo", "SNR",
                "confirmation strategy", "implicit/explicit confirmation"],
    "links": [("faster-whisper (Segment/Word-Felder)", "https://github.com/SYSTRAN/faster-whisper")],
    "search": ["confidence-based confirmation strategy spoken dialogue system", "implicit explicit confirmation VoiceXML"],
    "requires": ["faster_whisper"],
    "mic": True,
}

import sys

import numpy as np

import common
from common import say

# Schwellen für den kombinierten Konfidenzwert 0..1 (siehe score()); per Argument überschreibbar:
#   a7_konfidenz.py --hoch 0.75 --niedrig 0.45
HIGH, LOW = 0.70, 0.45
for i, a in enumerate(sys.argv):
    if a == "--hoch":
        HIGH = float(sys.argv[i + 1])
    if a == "--niedrig":
        LOW = float(sys.argv[i + 1])


def analyse(audio):
    text, segs, _ = common.transcribe(audio, word_timestamps=True)
    words = [w for s in segs for w in s.words]
    vsegs = common.vad(audio, min_silence_ms=300, pad_ms=30)
    speech = sum(s["end"] - s["start"] for s in vsegs) / common.SR
    # SNR grob: Energie in VAD-Sprache vs. Energie außerhalb (Pausen/Rauschen)
    mask = np.zeros(len(audio), bool)
    for s in vsegs:
        mask[s["start"]:s["end"]] = True
    p_speech = np.mean(audio[mask] ** 2) if mask.any() else 0.0
    p_noise = np.mean(audio[~mask] ** 2) if (~mask).any() else 1e-12
    return {
        "text": text,
        "avg_logprob": float(np.mean([s.avg_logprob for s in segs])) if segs else -5.0,
        "no_speech": float(max((s.no_speech_prob for s in segs), default=1.0)),
        "min_word": min(words, key=lambda w: w.probability) if words else None,
        "mean_word_p": float(np.mean([w.probability for w in words])) if words else 0.0,
        "n_words": len(words),
        "rate": len(words) / speech if speech else 0.0,
        "level_db": 10 * np.log10(p_speech + 1e-12),
        "snr_db": 10 * np.log10((p_speech + 1e-12) / (p_noise + 1e-12)),
    }


def score(r):
    """Kombinierter Wert 0..1. Bewusst einfach und erklärbar statt gelernt:
    Mittel der Wortwahrscheinlichkeiten, abgewertet bei hoher no_speech_prob,
    sehr kurzen Äußerungen (1 Wort = kein Kontext für das Sprachmodell) und schlechtem SNR."""
    s = r["mean_word_p"] * (1 - r["no_speech"])
    if r["n_words"] <= 1:
        s *= 0.8
    if r["snr_db"] < 10:
        s *= 0.8
    return s


def strategy(s, text):
    if s >= HIGH:
        return "implizit", f"Gut: „{text}“. (weiter im Dialog, ohne Nachfrage)"
    if s >= LOW:
        return "explizit", f"Habe ich richtig verstanden: „{text}“?"
    return "wiederholen", "Entschuldigung, können Sie das bitte noch einmal sagen?"


if "--mic" in sys.argv or [a for a in sys.argv[1:] if not a.startswith("-") and not a.replace(".", "").isdigit()]:
    audio, src = common.audio_from_args()
    inputs = [(src, audio)]
else:
    inputs = [(f"„{common.sample_text(n)}“", common.read_wav(common.sample(n)))
              for n in ("termin", "labor", "stockend", "kind", "kind2")]
    # Rauschen dazu: gleiche Aufnahme, deutlich schlechteres SNR
    noisy = common.read_wav(common.sample("termin"))
    noisy = noisy + np.random.default_rng(0).normal(0, 0.05, len(noisy)).astype(np.float32)
    inputs.append(("„termin“ + Rauschen", noisy))

say(f"Schwellen: implizit ab {HIGH:.2f}, explizit ab {LOW:.2f}, darunter Wiederholung\n")
for name, audio in inputs:
    r = analyse(audio)
    s = score(r)
    kind, reply = strategy(s, r["text"])
    say(f"== {name}")
    say(f"   erkannt:        {r['text']!r}")
    mw = r["min_word"]
    say(f"   avg_logprob {r['avg_logprob']:6.2f}   no_speech {r['no_speech']:.2f}   "
        f"Wort-p Ø {r['mean_word_p']:.2f}   unsicherstes Wort: "
        f"{(mw.word.strip() + f' ({mw.probability:.2f})') if mw else '-'}")
    say(f"   Tempo {r['rate']:.1f} Wörter/s Sprechzeit   Pegel {r['level_db']:.0f} dBFS   SNR ~{r['snr_db']:.0f} dB")
    bar = "#" * int(s * 30)
    say(f"   Konfidenz {s:.2f} |{bar:<30}|  →  {kind.upper()}")
    say(f"   Antwort: {reply}\n")

say("Lesehilfe: Einzelwörter sind für Whisper schwer (kein Satzkontext) – genau die Lage beim")
say("Sprechtrainer. Dort hilft eine Liste erwarteter Wörter mehr als ein größeres Modell.")
