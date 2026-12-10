"""Hierarchisches Statechart (Harel): globale Handler einmal im Elternzustand.

Eigene Mini-Implementierung (~60 Zeilen), damit das Prinzip sichtbar bleibt:
  * Zustände bilden einen Baum. Ein Ereignis wird zuerst im aktuellen (Blatt-)Zustand
    gesucht, dann im Elternzustand, dann dessen Eltern … bis zur Wurzel (event bubbling).
  * „Auflegen“ und „Hilfe“ stehen deshalb nur EINMAL in der Wurzel und gelten überall.
  * Der Anliegen-Wechsel („ach, lieber absagen“) steht einmal im Elternzustand „Anliegen“
    und gilt in allen Unterzuständen von Vereinbaren/Ändern/Absagen.
  * Beim Übergang werden exit-/entry-Aktionen bis zum gemeinsamen Vorfahren (LCA) ausgeführt.
Der Standard dafür ist W3C SCXML (Demo „SCXML-Interpreter“); in Python bietet
pytransitions eine HierarchicalMachine.
Bedienung: Zuerst läuft ein Beispielgespräch, danach eigene Sätze über die stdin-Zeile.
"""
META = {
    "title": "Statechart: hierarchische Zustände",
    "group": 2, "order": 2,
    "summary": "Mini-Statechart mit Zustandsbaum: Ereignisse steigen vom aktuellen Zustand zur Wurzel auf, "
               "deshalb stehen globale Handler (Auflegen, Hilfe) und der Anliegen-Wechsel nur einmal oben. "
               "Zeigt exit-/entry-Folge über den gemeinsamen Vorfahren. Beispielgespräch, danach eigene "
               "Eingaben über die stdin-Zeile.",
    "technik": ["Statechart", "Harel", "hierarchischer Zustand", "event bubbling", "LCA", "entry/exit"],
    "links": [("W3C SCXML", "https://www.w3.org/TR/scxml/"),
              ("pytransitions (HierarchicalMachine)", "https://github.com/pytransitions/transitions")],
    "search": ["Harel statecharts 1987", "hierarchical state machine dialogue"],
    "requires": [],
}

import sys

import _nlu
from common import say


class State:
    def __init__(self, name, parent=None, initial=None, prompt=None):
        self.name, self.parent, self.initial, self.prompt = name, parent, initial, prompt
        self.on: dict[str, str] = {}             # Ereignis → Zielzustand (Name)

    def ancestors(self):
        s, out = self, []
        while s:
            out.append(s)
            s = s.parent
        return out                              # [self, parent, …, root]


class Statechart:
    def __init__(self):
        self.states: dict[str, State] = {}
        self.current: State | None = None

    def add(self, name, parent=None, initial=None, prompt=None):
        self.states[name] = State(name, self.states.get(parent), initial, prompt)
        return self.states[name]

    def leaf(self, s: State) -> State:
        while s.initial:                        # zusammengesetzter Zustand → in den Startzustand absteigen
            s = self.states[s.initial]
        return s

    def dispatch(self, event: str) -> bool:
        for s in self.current.ancestors():       # event bubbling: Blatt → Wurzel
            if event in s.on:
                self.transition(self.states[s.on[event]], handled_in=s.name, event=event)
                return True
        return False

    def transition(self, target: State, handled_in="", event=""):
        target = self.leaf(target)
        src_chain, dst_chain = self.current.ancestors(), target.ancestors()
        lca = next((s for s in src_chain if s in dst_chain), None)
        exits = [s.name for s in src_chain[: src_chain.index(lca)]] if lca else []
        entries = [s.name for s in reversed(dst_chain[: dst_chain.index(lca)])] if lca else []
        say(f"   [{event} behandelt in '{handled_in}'] exit {exits or '-'} · entry {entries or '-'}")
        self.current = target
        if target.prompt:
            say(f"Assistent: {target.prompt}")


sc = Statechart()
root = sc.add("Gespräch", initial="Anliegen")
sc.add("Anliegen", "Gespräch", initial="Auswahl")
sc.add("Auswahl", "Anliegen", prompt="Was kann ich für Sie tun?")
sc.add("Vereinbaren", "Anliegen", initial="V_Datum")
sc.add("V_Datum", "Vereinbaren", prompt="An welchem Tag möchten Sie kommen?")
sc.add("V_Bestätigen", "Vereinbaren", prompt="Soll ich den Termin eintragen?")
sc.add("Ändern", "Anliegen", initial="A_Welcher")
sc.add("A_Welcher", "Ändern", prompt="Welchen Termin möchten Sie ändern?")
sc.add("A_Neu", "Ändern", prompt="Auf welchen Tag möchten Sie verschieben?")
sc.add("Absagen", "Anliegen", initial="X_Bestätigen")
sc.add("X_Bestätigen", "Absagen", prompt="Soll ich Ihren Termin absagen?")
sc.add("Hilfe", "Gespräch", prompt="Sie können einen Termin vereinbaren, ändern oder absagen. Was möchten Sie?")
sc.add("Ende", "Gespräch", prompt="Auf Wiederhören!")

# Globale Handler: genau EINMAL, in der Wurzel
root.on.update({"goodbye": "Ende", "help": "Hilfe"})
# Anliegen-Wechsel: einmal im Elternzustand – gilt in allen Unterzuständen
for s in ("Anliegen", "Hilfe"):
    sc.states[s].on.update({"book_appointment": "Vereinbaren", "reschedule_appointment": "Ändern",
                            "cancel_appointment": "Absagen"})
# Lokale Kanten (der eigentliche Ablauf)
sc.states["V_Datum"].on["date"] = "V_Bestätigen"
sc.states["V_Bestätigen"].on.update({"affirm": "Auswahl", "deny": "V_Datum"})
sc.states["A_Welcher"].on["date"] = "A_Neu"
sc.states["A_Neu"].on["date"] = "Auswahl"
sc.states["X_Bestätigen"].on.update({"affirm": "Auswahl", "deny": "Auswahl"})

n_edges = sum(len(s.on) for s in sc.states.values())


def events_of(text: str) -> list[str]:
    """Satz → Ereignisse in Prioritätsreihenfolge (Intent vor Slot vor ja/nein)."""
    n = _nlu.parse(text, fixed=True)
    ev = [i for i in ("cancel_appointment", "reschedule_appointment", "book_appointment") if i in n.intents]
    if "hilfe" in text.lower():
        ev.append("help")
    if n.date:
        ev.append("date")
    ev += ["affirm"] * n.affirm + ["deny"] * n.deny
    if "goodbye" in n.intents:
        ev.append("goodbye")
    return ev


def turn(text: str):
    say(f"Anrufer: {text}")
    evs = events_of(text)
    for e in evs:
        if sc.dispatch(e):                      # erstes Ereignis, das irgendwo im Baum behandelt wird
            break
    else:
        say(f"   [nicht behandelt: {evs or 'keine Ereignisse'}] Assistent: Das habe ich nicht verstanden.")
    say(f"   aktueller Zustand: {' / '.join(s.name for s in reversed(sc.current.ancestors()))}")


say(f"Statechart mit {len(sc.states)} Zuständen und nur {n_edges} Kanten "
    "(globale Handler 2× statt in jedem Zustand).\n")
sc.current = sc.leaf(root)
say(f"Assistent: {sc.current.prompt}")
for t in ["Ich möchte einen Termin vereinbaren", "am Freitag", "Hilfe", "Ich möchte meinen Termin ändern",
          "den 15. Dezember", "ach, sagen Sie ihn lieber ab", "ja", "Tschüss"]:
    turn(t)
    if sc.current.name == "Ende":
        break

say("\n--- Jetzt selbst: Sätze über die stdin-Zeile eingeben (leere Zeile oder EOF beendet) ---")
sc.current = sc.leaf(root)
say(f"Assistent: {sc.current.prompt}")
for line in sys.stdin:
    if not line.strip():
        break
    turn(line.strip())
    if sc.current.name == "Ende":
        break
