"""Paralinguistik mit openSMILE: eGeMAPS-Merkmale (wie gesprochen wird, nicht was).

eGeMAPS (extended Geneva Minimalistic Acoustic Parameter Set, Eyben et al. 2016) ist ein
standardisierter Satz von 88 Merkmalen für Stimme und Sprechweise: Tonhöhe (F0),
Lautheit, Stimmqualität (Jitter, Shimmer, HNR), Formanten, Spektrum, Rhythmus. Er ist die
übliche Basis in der Forschung (Interspeech-Challenges), weil die Merkmale interpretierbar
und zwischen Studien vergleichbar sind.

Die Demo vergleicht synthetische Stimmen (Thorsten = männlich, Kerstin = weiblich,
normal vs. langsam/stockend) und zeigt eine lesbare Auswahl. Keine Diagnose: Die Werte
beschreiben die Aufnahme, nicht den Menschen.
"""
META = {
    "title": "openSMILE eGeMAPS",
    "group": 6, "order": 1,
    "summary": "Berechnet die 88 eGeMAPS-Functionals mit openSMILE für mehrere Aufnahmen und zeigt "
               "eine lesbare Auswahl als Tabelle: Tonhöhe (F0 in Halbtönen), Lautheit, Jitter/Shimmer/HNR "
               "(Stimmqualität), stimmhafte Segmente pro Sekunde (Rhythmus/Sprechtempo). "
               "Männlich/weiblich und schnell/stockend unterscheiden sich deutlich. Keine Diagnose.",
    "technik": ["openSMILE", "eGeMAPS", "Functionals", "LLD", "F0", "Jitter", "Shimmer", "HNR"],
    "links": [("openSMILE (GitHub)", "https://github.com/audeering/opensmile"),
              ("opensmile-python", "https://github.com/audeering/opensmile-python")],
    "search": ["eGeMAPS Eyben 2016 Geneva Minimalistic Acoustic Parameter Set"],
    "requires": ["opensmile"],
    "mic": True,
}

import sys

import opensmile

import common
from common import say

smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                        feature_level=opensmile.FeatureLevel.Functionals)

# (Spaltenname, Kurzname, Einheit, Erklärung) – bewusst wenige, gut interpretierbare Merkmale
SHOW = [
    ("F0semitoneFrom27.5Hz_sma3nz_amean", "F0 Mittel", "HT", "Tonhöhe in Halbtönen über 27,5 Hz (12 HT = 1 Oktave)"),
    ("F0semitoneFrom27.5Hz_sma3nz_stddevNorm", "F0 Variation", "", "Sprachmelodie: klein = monoton"),
    ("loudness_sma3_amean", "Lautheit", "", "wahrgenommene Lautheit (Modell nach Zwicker)"),
    ("jitterLocal_sma3nz_amean", "Jitter", "", "Schwankung der Periodendauer von Schwingung zu Schwingung"),
    ("shimmerLocaldB_sma3nz_amean", "Shimmer", "dB", "Schwankung der Amplitude von Schwingung zu Schwingung"),
    ("HNRdBACF_sma3nz_amean", "HNR", "dB", "Harmonics-to-Noise Ratio: groß = klare Stimme, klein = behaucht/heiser"),
    ("VoicedSegmentsPerSec", "stimmh. Seg./s", "", "Rhythmus, grob ~ Silben pro Sekunde"),
    ("MeanUnvoicedSegmentLength", "Ø stimmlos", "s", "mittlere Länge stimmloser Abschnitte inkl. Pausen"),
]

if "--mic" in sys.argv or [a for a in sys.argv[1:] if not a.startswith("-")]:
    audio, src = common.audio_from_args()
    inputs = [("eigene Aufnahme", audio)]
else:
    inputs = [(f"{n} ({common.SAMPLES[n][1].split('-')[1]}, Tempo {common.SAMPLES[n][2]})",
               common.read_wav(common.sample(n))) for n in ("termin", "labor", "absagen", "stockend", "schoen")]

rows = []
for name, audio in inputs:
    df = smile.process_signal(audio, common.SR)
    rows.append((name, df.iloc[0]))

say(f"eGeMAPSv02: {len(rows[0][1])} Merkmale je Aufnahme, hier {len(SHOW)} ausgewählt.\n")
w = max(len(n) for n, _ in rows) + 2
say("Aufnahme".ljust(w) + "".join(s[1].rjust(15) for s in SHOW))
for name, r in rows:
    say(name.ljust(w) + "".join(f"{r[s[0]]:15.3f}" for s in SHOW))

say("\nMerkmale:")
for col, short, unit, expl in SHOW:
    say(f"  {short:15s} {('[' + unit + ']') if unit else '':5s} {expl}")
if len(rows) > 1:
    f0 = {n: r[SHOW[0][0]] for n, r in rows}
    m = [v for n, v in f0.items() if "thorsten" in n]
    f = [v for n, v in f0.items() if "kerstin" in n]
    say(f"\nBeobachtung: Kerstin liegt im Mittel {sum(f) / len(f) - sum(m) / len(m):.1f} Halbtöne über Thorsten")
    say("(bei natürlichen Stimmen sind es oft eher ~7–12 HT; die Synthesestimmen liegen enger beieinander).")
    say("Die langsamen/stockenden Aufnahmen haben weniger stimmhafte Segmente pro Sekunde und")
    say("längere stimmlose Abschnitte (Pausen) – das ist die Sprechweise, nicht die Stimme.")
say("\nHinweis: Das sind Beschreibungen der Aufnahme – keine Diagnose. Schlüsse auf Gesundheit")
say("wären Gesundheitsdaten (DSGVO Art. 9).")
