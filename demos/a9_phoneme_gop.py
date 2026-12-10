"""Aussprache einzelner Laute: Phonem-Erkennung (wav2vec2) und Goodness of Pronunciation.

1. Phonem-Erkenner: facebook/wav2vec2-xlsr-53-espeak-cv-ft – wav2vec2 (XLSR-53, auf 53
   Sprachen vortrainiert), feinjustiert mit CTC auf espeak-Phoneme (Common Voice). Ausgabe
   ist eine Folge von IPA-Phonemen statt Wörtern – sprachunabhängig.
2. Soll-Phoneme: espeak-ng-Phonemisierung des erwarteten Worts; piper-tts bringt espeak-ng
   als espeakbridge mit (dieselbe Phonemisierung, mit der Piper spricht).
3. CTC-Forced-Alignment (Viterbi, hier in numpy): ordnet jedem Soll-Phonem die Audio-Frames zu.
4. GOP (Goodness of Pronunciation, Witt & Young 2000), vereinfacht: je Phonem Mittel über
   seine Frames von  log P(Soll-Phonem) − max log P(beliebiges Phonem).  0 = das Modell hält
   genau dieses Phonem für das wahrscheinlichste; stark negativ = klang nach etwas anderem.

Simuliert: „Oma“ richtig vs. „Uma“ und „Schule“ vs. „Sule“ (typischer Kinderfehler).
KEINE DIAGNOSE – ein Hilfsmaß für Übungen; Aussprache beurteilt die Logopädie.
"""
META = {
    "title": "Phoneme + Goodness of Pronunciation",
    "group": 9, "order": 3,
    "summary": "Erkennt mit wav2vec2 (XLSR-53, espeak-Phoneme) die gesprochenen Laute, phonemisiert das "
               "erwartete Wort mit espeak-ng (aus piper-tts), richtet beides per CTC-Forced-Alignment "
               "(Viterbi in numpy) aus und berechnet je Laut einen GOP-Wert. Beispiele: Oma vs. „Uma“, "
               "Schule vs. „Sule“. Mit Mikrofon: --wort <Wort> als Argument. Keine Diagnose.",
    "technik": ["Phonem-Erkennung", "wav2vec2", "XLSR-53", "CTC", "Forced Alignment", "Viterbi",
                "Goodness of Pronunciation", "GOP", "espeak-ng", "IPA"],
    "links": [("wav2vec2-xlsr-53-espeak-cv-ft", "https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft"),
              ("espeak-ng", "https://github.com/espeak-ng/espeak-ng"),
              ("CTC (Graves et al. 2006, Distill-Erklärung)", "https://distill.pub/2017/ctc/")],
    "search": ["Goodness of Pronunciation Witt Young 2000", "CTC forced alignment Viterbi",
               "mispronunciation detection wav2vec2"],
    "requires": ["torch", "transformers"],
    "mic": True,
    "download": "Modell ~1,2 GB (einmalig in ~/.cache/huggingface)",
}

import json
import re
import sys
import unicodedata

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

import common
import _listener
from common import say

REPO = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"


def load():
    say(f"Lade {REPO} …")
    try:
        fe = Wav2Vec2FeatureExtractor.from_pretrained(REPO, local_files_only=True)
        model = Wav2Vec2ForCTC.from_pretrained(REPO, local_files_only=True)
        vocab_file = hf_hub_download(REPO, "vocab.json", local_files_only=True)
    except OSError:
        fe = Wav2Vec2FeatureExtractor.from_pretrained(REPO)
        model = Wav2Vec2ForCTC.from_pretrained(REPO)
        vocab_file = hf_hub_download(REPO, "vocab.json")
    model.eval()
    vocab = json.load(open(vocab_file, encoding="utf-8"))
    return fe, model, vocab


fe, model, vocab = load()
id2tok = {i: t for t, i in vocab.items()}
BLANK = vocab.get("<pad>", 0)
TOKENS = sorted((t for t in vocab if not t.startswith("<")), key=len, reverse=True)   # längste zuerst


def expected_phonemes(word: str) -> list[str]:
    """espeak-ng (Stimme de) → IPA → in Tokens des Modell-Vokabulars zerlegen (längster Treffer)."""
    from piper_tts import espeakbridge
    from piper_tts.phonemize_espeak import ESPEAK_DATA_DIR, ESPEAK_LOCK
    with ESPEAK_LOCK:
        espeakbridge.initialize(str(ESPEAK_DATA_DIR))
        espeakbridge.set_voice("de")
        ipa = "".join(p for p, _, _ in espeakbridge.get_phonemes(word))
    ipa = unicodedata.normalize("NFC", re.sub(r"[ˈˌ.,!? \-]", "", ipa))
    out, i = [], 0
    while i < len(ipa):
        tok = next((t for t in TOKENS if ipa.startswith(t, i)), None)
        if tok is None:                 # Zeichen ohne Entsprechung im Vokabular überspringen
            i += 1
            continue
        out.append(tok)
        i += len(tok)
    return out


def posteriors(audio):
    with torch.no_grad():
        x = fe(audio, sampling_rate=common.SR, return_tensors="pt")["input_values"]
        return torch.log_softmax(model(x).logits[0], dim=-1).numpy()          # T × V


def greedy(lp):
    ids = lp.argmax(-1)
    out, prev = [], None
    for i in ids:
        if i != prev and i != BLANK:
            out.append(id2tok[int(i)])
        prev = i
    return out


def force_align(lp, target_ids):
    """CTC-Viterbi: bestes Alignment von target (mit Blanks dazwischen) auf T Frames.
    Liefert je Ziel-Phonem die Liste seiner Frames."""
    T = lp.shape[0]
    ext = [BLANK]
    for t in target_ids:
        ext += [t, BLANK]
    S = len(ext)
    NEG = -1e9
    dp = np.full((T, S), NEG)
    bp = np.zeros((T, S), dtype=int)
    dp[0, 0] = lp[0, ext[0]]
    if S > 1:
        dp[0, 1] = lp[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            cands = [(dp[t - 1, s], s)]
            if s >= 1:
                cands.append((dp[t - 1, s - 1], s - 1))
            if s >= 2 and ext[s] != BLANK and ext[s] != ext[s - 2]:
                cands.append((dp[t - 1, s - 2], s - 2))     # Blank überspringen, wenn Nachbarn verschieden
            best, arg = max(cands)
            dp[t, s] = best + lp[t, ext[s]]
            bp[t, s] = arg
    s = S - 1 if S == 1 or dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    frames = [[] for _ in target_ids]
    for t in range(T - 1, -1, -1):
        if ext[s] != BLANK:
            frames[(s - 1) // 2].append(t)
        s = bp[t, s]
    return [sorted(f) for f in frames]


def base(tok):
    """Länge (ː) und a/ɑ nicht unterscheiden: espeak schreibt „Oma“ als /oːmɑː/, das Modell
    hört /oma/ – das ist keine Fehlaussprache, sondern eine Konventionsfrage der Transkription."""
    return tok.replace("ː", "").replace("ɑ", "a")


def gop(lp, target, frames):
    nonblank = np.delete(lp, BLANK, axis=1)
    res = []
    for tok, fr in zip(target, frames):
        if not fr:
            res.append((tok, None, ""))
            continue
        ids = [i for t, i in vocab.items() if not t.startswith("<") and base(t) == base(tok)]
        g = float(np.mean(lp[fr][:, ids].max(axis=1) - nonblank[fr].max(axis=1)))
        best = id2tok[int(np.argmax(np.bincount(lp[fr].argmax(-1), minlength=lp.shape[1])))]
        res.append((tok, g, best))
    return res


def show(label, audio, word):
    lp = posteriors(audio)
    target = expected_phonemes(word)
    frames = force_align(lp, [vocab[t] for t in target])
    say(f"== {label}")
    say(f"   Soll ({word}):  /{' '.join(target)}/")
    say(f"   erkannt:       /{' '.join(greedy(lp))}/")
    line = []
    for tok, g, best in gop(lp, target, frames):
        if g is None:
            line.append(f"{tok}: -")
        else:
            flag = "ok" if g > -1.0 else ("?" if g > -3.0 else "!!")
            line.append(f"{tok}: {g:5.1f} {flag}" + (f" (klang wie {best})" if flag != "ok" and base(best) != base(tok) else ""))
    say("   GOP je Laut:   " + " | ".join(line) + "\n")


if "--mic" in sys.argv or [a for a in sys.argv[1:] if not a.startswith("-")]:
    word = sys.argv[sys.argv.index("--wort") + 1] if "--wort" in sys.argv else "Oma"
    if "--mic" in sys.argv:
        say(f"Sag das Wort: {word}")
        audio = common.record(3.0)
    else:
        audio = common.read_wav([a for a in sys.argv[1:] if not a.startswith("-") and a != word][0])
    show("eigene Aufnahme", audio, word)
else:
    for spoken, expected in (("Oma.", "Oma"), ("Uma.", "Oma"), ("Schule.", "Schule"), ("Sule.", "Schule"),
                             ("Katze.", "Katze"), ("Tatze.", "Katze")):
        show(f"gesprochen „{spoken}“, erwartet „{expected}“", _listener.sim_answer(spoken), expected)

say("Lesehilfe: GOP nahe 0 = Laut wie erwartet; < -1 fraglich; < -3 klang deutlich nach etwas anderem.")
say("Synthetische Stimme, ein Erwachsenenmodell, Kinderstimmen sind schwieriger. KEINE DIAGNOSE –")
say("ein Hilfsmaß für Übungen, die Beurteilung der Aussprache bleibt bei der Logopädie.")
