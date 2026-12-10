"""Kombinationsexplosion: Wie viele Kanten braucht ein Dialog mit wachsendem Funktionsumfang?

Modell: t Anliegen (Termin vereinbaren, ändern, absagen, Labor, Rezept, …), jedes mit k
Zuständen (z. B. Datum? → Bestätigen? → Fertig), dazu g globale Intents, die überall gelten
müssen (Hilfe, Auflegen, Wiederholen, „Mensch bitte“). Außerdem soll man jederzeit das
Anliegen wechseln können („ach, sagen Sie ihn lieber ab“ – die Querkante Ändern ↔ Absagen).

  flache FSM      : jede Kante einzeln – Hauptpfad + Wechsel aus jedem Zustand + global aus jedem Zustand
  Statechart      : Wechsel einmal im Elternzustand „Anliegen“, globale Handler einmal in der Wurzel
  Slot-Filling    : keine Kanten; je Anliegen ein Formular (Liste fehlender Slots) + globale Handler
Dazu die Zahl der Intent-Paare, deren Regex sich gegenseitig stören können.
"""
META = {
    "title": "Skalierung: Kanten zählen",
    "group": 2, "order": 1,
    "summary": "Rechnet vor, wie die Kantenzahl einer flachen FSM mit Zuständen × Intents wächst, und "
               "vergleicht mit hierarchischem Statechart (globale Handler einmal oben) und Form/Slot-"
               "Filling (Zustand berechnet statt gezeichnet). Zusätzlich: Zahl der Intent-Paare, die "
               "bei Regex-NLU auf Konflikte geprüft werden müssten.",
    "technik": ["FSM", "Kombinationsexplosion", "Statechart", "Slot-Filling", "state explosion"],
    "links": [("W3C SCXML (Statecharts als XML)", "https://www.w3.org/TR/scxml/"),
              ("Harel 1987: Statecharts – A Visual Formalism (ScienceDirect)",
               "https://www.sciencedirect.com/science/article/pii/0167642387900359")],
    "search": ["state explosion problem finite state machine", "Rasa forms"],
    "requires": [],
}

from common import say

K, G = 3, 4                                     # Zustände je Anliegen, globale Intents

say(f"Annahme: je Anliegen {K} Zustände, {G} globale Intents (Hilfe, Auflegen, Wiederholen, Mensch).\n")
say(f"{'Anliegen':>8} | {'Zustände':>8} | {'flache FSM':>10} | {'Statechart':>10} | {'Slot-Filling':>12} | {'Regex-Paare':>11}")
say("-" * 74)
for t in (1, 2, 3, 4, 6, 8, 10, 15, 20):
    n = t * K
    main = t * K                                # Einstieg + Pfad je Anliegen
    flat = main + n * (t - 1) + n * G           # Wechsel und globale Intents aus JEDEM Zustand
    hier = main + t + G                         # Wechsel einmal im Elternzustand, global einmal in der Wurzel
    slot = t + G                                # ein Formular je Anliegen + globale Handler (Regeln, keine Kanten)
    pairs = (t + G) * (t + G - 1) // 2
    say(f"{t:>8} | {n:>8} | {flat:>10} | {hier:>10} | {slot:>12} | {pairs:>11}")

say("""
Lesart:
* Die flache FSM wächst quadratisch mit der Zahl der Anliegen (Wechselkanten) und
  linear mit Zuständen × globalen Intents. Bei 10 Anliegen sind es über 400 Kanten –
  jede braucht einen Test.
* Das Statechart wächst nur linear: „Auflegen“ steht einmal in der Wurzel und gilt
  in allen Unterzuständen (siehe Demo „Statechart: hierarchische Zustände“).
* Beim Slot-Filling zeichnet man gar keine Kanten: Der nächste Schritt ergibt sich
  aus den noch fehlenden Slots (Demo „Form/Slot-Filling“).
* Unabhängig davon wächst bei Regex-NLU die Zahl möglicher Konflikte zwischen
  Intents quadratisch – ein Grund für gelernte Klassifikatoren (Ast 3).""")
