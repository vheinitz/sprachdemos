"""Daten-Augmentierung im Stil von nlpaug: saubere Sätze gezielt „verschmutzen“.

Template-Sätze sind zu ordentlich. Gesprochene Sprache (besonders von älteren, unsicheren
oder sehr jungen Sprechern) enthält Füllwörter, Wiederholungen, Abbrüche; die ASR fügt
Verhörer hinzu. Augmentierung erzeugt aus jedem Trainingssatz Varianten mit genau diesen
Störungen – das Modell lernt, sie zu ignorieren. nlpaug bietet das als Bibliothek (Zeichen-,
Wort- und Satz-Augmenter, auch mit Sprachmodellen); hier jede Operation in ein paar
Zeilen, damit man sieht, was passiert.

Am Ende misst die Demo, ob es etwas bringt: TF-IDF-Modell mit und ohne augmentierte Daten
auf demselben Testset (falls scikit-learn installiert ist).
"""
META = {
    "title": "Augmentierung (nlpaug-Stil)",
    "group": 4, "order": 2,
    "summary": "Fünf Störoperationen einzeln sichtbar: Füllwörter einfügen, Wörter wiederholen "
               "(Stottern), Tippfehler/Verhörer (Zeichen tauschen, ASR-typische Verwechslungen wie "
               "t→d), Synonyme ersetzen, Wörter auslassen. Danach Vergleich: TF-IDF-Klassifikator mit "
               "und ohne augmentierte Trainingsdaten auf dem schweren Testset.",
    "technik": ["data augmentation", "nlpaug", "noise injection", "disfluencies", "synonym replacement"],
    "links": [("nlpaug (GitHub)", "https://github.com/makcedward/nlpaug"),
              ("Paper: EDA – Easy Data Augmentation", "https://arxiv.org/abs/1901.11196")],
    "search": ["disfluency augmentation spoken language understanding"],
    "requires": [],
}

import importlib.util
import random

import common  # noqa: F401
from common import say
import _nlu_data as D

rnd = random.Random(42)

FILLERS = ["äh", "ähm", "also", "hm", "naja", "sozusagen", "halt", "mal"]
# Kleine, handgeschriebene Synonymliste – nlpaug nutzt dafür WordNet oder ein Sprachmodell
SYNONYMS = {"möchte": ["will", "würde gern", "hätte gern"], "termin": ["Arzttermin", "Termin bei Ihnen"],
            "absagen": ["stornieren", "streichen"], "verschieben": ["verlegen", "umlegen"],
            "ergebnisse": ["Werte", "Befunde"], "ja": ["jawohl", "genau"], "nein": ["nee", "nö"],
            "danke": ["dankeschön", "vielen Dank"], "bitte": ["gerne", "wenn's geht"]}
# Typische Verhörer der ASR im Deutschen: stimmhaft/stimmlos, Vokallänge, Komposita getrennt
ASR_CONFUSIONS = [("t", "d"), ("p", "b"), ("k", "g"), ("ie", "i"), ("ä", "e"), ("ss", "s")]


def fillers(s):
    w = s.split()
    for _ in range(rnd.randint(1, 2)):
        w.insert(rnd.randint(0, len(w)), rnd.choice(FILLERS))
    return " ".join(w)


def stutter(s):
    """Wiederholung eines Wortes oder Satzanfangs – „ich... ich möchte“."""
    w = s.split()
    i = rnd.randrange(min(3, len(w)))
    return " ".join(w[:i] + [w[i] + "..."] + w[i:])


def typo(s):
    """Ein Zeichenfehler: Vertauschen oder eine ASR-typische Verwechslung (Termin → Dermin)."""
    w = s.split()
    i = rnd.randrange(len(w))
    word = w[i]
    hits = [(a, b) for a, b in ASR_CONFUSIONS if a in word.lower()]
    if hits and rnd.random() < 0.7:
        a, b = rnd.choice(hits)
        j = word.lower().index(a)
        word = word[:j] + (b.upper() if word[j].isupper() else b) + word[j + len(a):]
    elif len(word) > 3:
        j = rnd.randrange(len(word) - 1)
        word = word[:j] + word[j + 1] + word[j] + word[j + 2:]
    w[i] = word
    return " ".join(w)


def synonym(s):
    w = s.split()
    idx = [i for i, x in enumerate(w) if x.lower().strip(",.?") in SYNONYMS]
    if not idx:
        return s
    i = rnd.choice(idx)
    w[i] = rnd.choice(SYNONYMS[w[i].lower().strip(",.?")])
    return " ".join(w)


def drop(s):
    """Ein Wort weglassen – wie verschluckte oder von der ASR verlorene Wörter."""
    w = s.split()
    if len(w) < 3:
        return s
    del w[rnd.randrange(len(w))]
    return " ".join(w)


OPS = {"Füllwörter": fillers, "Stottern": stutter, "Tippfehler/Verhörer": typo, "Synonym": synonym,
       "Auslassung": drop}

examples = ["ich möchte einen Termin am Freitag vereinbaren", "ich muss meinen Termin absagen",
            "liegen meine Laborergebnisse schon vor"]
for ex in examples:
    say(f"Original: {ex}")
    for name, op in OPS.items():
        say(f"  {name:<20} {op(ex)}")
    say("")


def augment(data, n=2):
    """Je Satz n Varianten mit 1–2 zufälligen Operationen."""
    out = []
    for text, y in data:
        for _ in range(n):
            t = text
            for op in rnd.sample(list(OPS.values()), rnd.randint(1, 2)):
                t = op(t)
            out.append((t, y))
    return out


aug = augment(D.TRAIN)
say(f"Trainingsdaten: {len(D.TRAIN)} Sätze + {len(aug)} augmentierte = {len(D.TRAIN) + len(aug)}")
for t, y in rnd.sample(aug, 6):
    say(f"  [{y}] {t}")

if importlib.util.find_spec("sklearn"):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    def acc(train, test):
        # Nur Wort-n-Gramme, damit der Effekt sichtbar wird: Zeichen-n-Gramme fangen
        # Tippfehler schon selbst ab (siehe Demo TF-IDF).
        clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=2000, C=10))
        clf.fit(*D.xy(train))
        X, y = D.xy(test)
        return sum(p == t for p, t in zip(clf.predict(X), y)) / len(y)

    # Zweites Testset: das schwere Testset zusätzlich verrauscht (andere Zufallsfolge als beim
    # Training) – simuliert stockende Sprecher plus ASR-Fehler.
    rnd.seed(999)
    noisy = augment(D.TEST, n=3)
    r = {(tr, te): acc(D.TRAIN + (aug if tr else []), D.TEST if te == "hart" else noisy)
         for tr in (0, 1) for te in ("hart", "rausch")}
    say("\nTF-IDF (nur Wörter), Accuracy:          ohne Augm.   mit Augm.")
    say(f"  schweres Testset ({len(D.TEST)} Sätze)            {r[0, 'hart']:>5.0%}      {r[1, 'hart']:>5.0%}")
    say(f"  dasselbe verrauscht ({len(noisy)} Sätze)        {r[0, 'rausch']:>5.0%}      {r[1, 'rausch']:>5.0%}")
    if r[1, "rausch"] > r[0, "rausch"]:
        say("Lesart: Augmentierung hilft hier gegen Rauschen (Füllwörter, Verhörer).")
    else:
        # Ehrliches Ergebnis statt Wunschdenken: Ein Wort-TF-IDF ignoriert unbekannte Wörter
        # ohnehin – ein Verhörer löscht Information, die auch augmentiertes Training nicht
        # zurückholt; zufällige Füllwörter verwässern dagegen die Gewichte.
        say("Lesart: Hier bringt Augmentierung nichts. Ein Wort-TF-IDF übergeht unbekannte Wörter "
            "ohnehin; ein Verhörer löscht Information, die Training nicht zurückholt. Augmentierung "
            "lohnt bei Modellen, die Zeichen/Abfolgen sehen (Zeichen-n-Gramme, Transformer-Fine-Tuning), "
            "und wenn die Originaldaten sehr gleichförmig sind. Immer messen, nicht annehmen.")
    say("Bei 35 Testsätzen ist ein Satz ~3 Prozentpunkte – Tendenz, kein Beweis.")
else:
    say("\n(scikit-learn fehlt – Vergleich mit/ohne Augmentierung übersprungen)")
