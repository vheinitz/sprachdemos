"""SCXML: Statechart als W3C-XML-Dokument, ausgeführt von einem Mini-Interpreter.

SCXML (State Chart XML, W3C-Empfehlung 2015) ist das Standardformat für Statecharts –
gedacht u. a. als Dialogsteuerung für VoiceXML-Plattformen. Ein Dokument beschreibt
<state> (verschachtelbar = compound state), <transition event=… target=…>, <final>,
<onentry>/<onexit> mit ausführbarem Inhalt wie <log>.
Der Interpreter hier (~50 Zeilen, xml.etree) kann: verschachtelte Zustände, initial-Attribut,
Ereignisse mit Präfix-Matching („error“ passt auf „error.asr“), Suche vom aktuellen Zustand
zur Wurzel, exit/entry bis zum gemeinsamen Vorfahren, <log>. Nicht unterstützt: <parallel>,
<history>, Datenmodell/cond, <send>. Für echte Projekte z. B. die Qt-SCXML-Engine (Qt 5.7+);
für Python nach „SCXML Python interpreter“ suchen.
"""
META = {
    "title": "SCXML-Interpreter",
    "group": 2, "order": 3,
    "summary": "Ein Dialog als W3C-SCXML-Dokument (im Code sichtbar) und ein Mini-Interpreter mit xml.etree: "
               "verschachtelte Zustände, Transitionen mit Präfix-Matching der Ereignisse, onentry/log. Spielt "
               "eine Ereignisfolge ab und zeigt Zustandskonfiguration, exit/entry und Log-Ausgaben.",
    "technik": ["SCXML", "W3C", "Statechart", "compound state", "onentry", "event descriptor"],
    "links": [("W3C SCXML-Empfehlung", "https://www.w3.org/TR/scxml/"),
              ("Qt SCXML (C++-Engine)", "https://doc.qt.io/qt-6/qtscxml-index.html")],
    "search": ["SCXML Python interpreter", "VoiceXML CCXML SCXML"],
    "requires": [],
}

import xml.etree.ElementTree as ET

from common import say

SCXML = """<?xml version="1.0"?>
<scxml xmlns="http://www.w3.org/2005/07/scxml" version="1.0" initial="gespraech">
  <state id="gespraech" initial="anliegen">
    <!-- globale Transitionen: gelten in allen Unterzuständen -->
    <transition event="goodbye" target="ende"/>
    <transition event="error.asr" target="nochmal"/>
    <state id="anliegen" initial="auswahl">
      <transition event="intent.book" target="vereinbaren"/>
      <transition event="intent.cancel" target="absagen"/>
      <state id="auswahl">
        <onentry><log expr="'Was kann ich für Sie tun?'"/></onentry>
      </state>
      <state id="vereinbaren" initial="v_datum">
        <state id="v_datum">
          <onentry><log expr="'An welchem Tag?'"/></onentry>
          <transition event="slot.date" target="v_bestaetigen"/>
        </state>
        <state id="v_bestaetigen">
          <onentry><log expr="'Ist das richtig?'"/></onentry>
          <transition event="answer.yes" target="auswahl"/>
          <transition event="answer.no" target="v_datum"/>
        </state>
      </state>
      <state id="absagen">
        <onentry><log expr="'Soll ich Ihren Termin absagen?'"/></onentry>
        <transition event="answer" target="auswahl"/>
      </state>
    </state>
    <state id="nochmal">
      <onentry><log expr="'Entschuldigung, bitte noch einmal.'"/></onentry>
      <transition event="intent" target="anliegen"/>
    </state>
  </state>
  <final id="ende">
    <onentry><log expr="'Auf Wiederhören!'"/></onentry>
  </final>
</scxml>"""

NS = "{http://www.w3.org/2005/07/scxml}"


class Interpreter:
    def __init__(self, xml: str):
        self.root = ET.fromstring(xml)
        self.parent, self.byid = {}, {}
        for p in self.root.iter():
            for c in p:
                self.parent[c] = p
            if p.get("id"):
                self.byid[p.get("id")] = p
        self.current = None
        self.enter_target(self.byid[self.root.get("initial")])

    def is_state(self, el):
        return el.tag in (NS + "state", NS + "final")

    def chain(self, el):                         # [el, Elternzustand, …] ohne <scxml>
        out = []
        while el is not None and self.is_state(el):
            out.append(el)
            el = self.parent.get(el)
        return out

    def run_onentry(self, el):
        for oe in el.findall(NS + "onentry"):
            for log in oe.findall(NS + "log"):
                say(f"      <log> {log.get('expr').strip(chr(39))}")

    def enter_target(self, target, src_chain=()):
        # Ziel ggf. über initial-Attribute bis zum Blatt auflösen
        leaf = target
        while leaf.get("initial"):
            leaf = self.byid[leaf.get("initial")]
        dst_chain = self.chain(leaf)
        lca = next((s for s in src_chain if s in dst_chain and s is not target), None)
        exits = list(src_chain[: src_chain.index(lca)]) if lca is not None else list(src_chain)
        entries = list(reversed(dst_chain[: dst_chain.index(lca)])) if lca is not None else list(reversed(dst_chain))
        if exits or entries:
            say(f"      exit {[e.get('id') for e in exits] or '-'}  entry {[e.get('id') for e in entries]}")
        for e in entries:
            self.run_onentry(e)
        self.current = leaf

    @staticmethod
    def matches(descriptor: str, event: str) -> bool:
        # SCXML: Ereignisdeskriptor passt, wenn er gleich oder ein Token-Präfix ist ("answer" ⊂ "answer.yes")
        return any(event == d or event.startswith(d + ".") for d in descriptor.split())

    def send(self, event: str):
        say(f"  Ereignis '{event}' in Zustand '{self.current.get('id')}'")
        if self.current.tag == NS + "final":
            say("      (Endzustand – Ereignis ignoriert)")
            return
        src_chain = self.chain(self.current)
        for st in src_chain:                     # vom Blatt zur Wurzel, Dokumentreihenfolge
            for tr in st.findall(NS + "transition"):
                if self.matches(tr.get("event", ""), event):
                    self.enter_target(self.byid[tr.get("target")], src_chain)
                    return
        say("      (kein passender Übergang – verworfen)")

    def config(self):
        return " / ".join(reversed([s.get("id") for s in self.chain(self.current)]))


say("SCXML-Dokument geladen. Startkonfiguration:")
it = Interpreter(SCXML)
say(f"  → {it.config()}\n")
for ev in ["intent.book", "slot.date", "answer.no", "error.asr", "intent.cancel", "intent.cancel",
           "answer.yes", "slot.date", "goodbye", "intent.book"]:
    it.send(ev)
    say(f"  → {it.config()}\n")

say("Zu beachten: In 'nochmal' fängt der Deskriptor 'intent' auch 'intent.cancel' ab (Präfix-Matching) –\n"
    "erst das zweite 'intent.cancel' führt zu 'absagen'; dort passt 'answer.yes' auf 'answer';\n"
    "'error.asr' und 'goodbye' sind nur einmal im äußeren Zustand 'gespraech' definiert;\n"
    "'slot.date' in 'auswahl' wird verworfen, weil dort niemand ein Datum erwartet.")
