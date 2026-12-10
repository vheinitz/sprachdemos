#!/usr/bin/env python3
"""Sprachdemos – Demo-Browser nach dem Vorbild von Qt Demo (qtdemo).

Links die Auswahlliste (nach den Ästen der Wissenskarte gruppiert, dazu Kombinationen),
rechts Kurzinfo mit Links, Voraussetzungen, Start-Button, Quelltext und Ausgabe.

Jede Demo ist ein eigenständiges Skript in demos/ mit einem Literal-Dict META am Anfang.
Der Launcher liest META per ast (ohne Import – so erscheinen auch Demos, deren Pakete
fehlen) und startet die Demo als eigenen Prozess mit demselben Interpreter. stdout/stderr
landen im Tab „Ausgabe“; über die Eingabezeile dort lassen sich Konsolen-Demos bedienen
(stdin).

META-Felder: title, group (1–9 = Ast der Wissenskarte, "K" = Kombination), order,
summary, technik (Stichwörter), links [(Text, URL)], search (Suchbegriffe ohne sichere URL),
requires (Python-Module), mic (Demo kann --mic), gui (öffnet eigenes Fenster),
download (Hinweis auf große Erst-Downloads), combines (Titel der kombinierten Techniken).

Aufruf:  .venv/bin/python app.py
"""
from __future__ import annotations

import ast
import importlib.util
import keyword
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import ttk

ROOT = Path(__file__).resolve().parent
DEMOS = ROOT / "demos"

GROUPS = {
    1: "1  Architektur: ASR → NLU → Dialog → TTS",
    2: "2  Skalierung des Dialogmanagers",
    3: "3  Kleine lokale Modelle für die NLU",
    4: "4  Trainingsdaten synthetisieren",
    5: "5  Grammatik in der Erkennung vs. Freitext",
    6: "6  Paralinguistik",
    7: "7  Adaptive Erkennung",
    8: "8  Prototyp für die Praxis",
    9: "9  Sprechtrainer",
    "K": "K  Kombinationen",
}


def load_meta(path: Path) -> dict | None:
    """META als Literal aus dem Quelltext lesen, ohne die Demo zu importieren."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError as e:
        return {"title": path.stem, "group": "K", "summary": f"Syntaxfehler: {e}", "broken": True}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "META" for t in node.targets):
            meta = ast.literal_eval(node.value)
            meta["file"] = path
            return meta
    return None


def missing_modules(meta: dict) -> list[str]:
    return [m for m in meta.get("requires", []) if importlib.util.find_spec(m) is None]


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Sprachdemos – lokale Sprachdialogsysteme")
        root.geometry("1380x860")
        ttk.Style().theme_use("clam")
        self.proc: subprocess.Popen | None = None
        self.outq: queue.Queue = queue.Queue()
        self.current: dict | None = None
        self.demos = [m for p in sorted(DEMOS.glob("*.py")) if (m := load_meta(p))]

        pw = ttk.PanedWindow(root, orient="horizontal")
        pw.pack(fill="both", expand=True)

        # ---- links: Suche + Baum
        left = ttk.Frame(pw, padding=6)
        pw.add(left, weight=1)
        ttk.Label(left, text="Sprachdemos", font=("TkDefaultFont", 15, "bold")).pack(anchor="w")
        ttk.Label(left, text="offline · Whisper · Piper · kleine Modelle", foreground="#666").pack(anchor="w")
        self.filter = tk.StringVar()
        self.filter.trace_add("write", lambda *_: self.fill_tree())
        e = ttk.Entry(left, textvariable=self.filter)
        e.pack(fill="x", pady=(8, 4))
        e.insert(0, "")
        self.tree = ttk.Treeview(left, show="tree", selectmode="browse")
        self.tree.pack(fill="both", expand=True)
        self.tree.tag_configure("group", font=("TkDefaultFont", 10, "bold"))
        self.tree.tag_configure("missing", foreground="#a0a0a0")
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        self.tree.bind("<Double-1>", lambda e: self.start())
        ttk.Label(left, text=f"{len(self.demos)} Demos · grau = Paket fehlt", foreground="#666").pack(anchor="w")

        # ---- rechts: Info, Buttons, Notebook (Code/Ausgabe)
        right = ttk.PanedWindow(pw, orient="vertical")
        pw.add(right, weight=3)

        top = ttk.Frame(right, padding=(8, 6))
        right.add(top, weight=2)
        self.info = tk.Text(top, wrap="word", height=14, relief="flat", bg="#fbfbfd",
                            font=("TkDefaultFont", 11), padx=10, pady=8, cursor="arrow")
        self.info.pack(fill="both", expand=True)
        self.info.tag_configure("h1", font=("TkDefaultFont", 16, "bold"), spacing3=6)
        self.info.tag_configure("h2", font=("TkDefaultFont", 11, "bold"), spacing1=8)
        self.info.tag_configure("dim", foreground="#666")
        self.info.tag_configure("ok", foreground="#2f9e44")
        self.info.tag_configure("bad", foreground="#c92a2a")
        self.info.tag_configure("link", foreground="#1c63c7", underline=True)
        self.info.tag_bind("link", "<Enter>", lambda e: self.info.config(cursor="hand2"))
        self.info.tag_bind("link", "<Leave>", lambda e: self.info.config(cursor="arrow"))
        self.links: dict[str, str] = {}

        bar = ttk.Frame(top)
        bar.pack(fill="x", pady=(6, 0))
        self.btn_start = ttk.Button(bar, text="Demo starten", command=self.start)
        self.btn_start.pack(side="left")
        self.use_mic = tk.BooleanVar(value=False)
        self.chk_mic = ttk.Checkbutton(bar, text="mit Mikrofon", variable=self.use_mic)
        self.chk_mic.pack(side="left", padx=10)
        ttk.Label(bar, text="Argumente:").pack(side="left")
        self.args = ttk.Entry(bar, width=30)
        self.args.pack(side="left", padx=4)
        self.btn_stop = ttk.Button(bar, text="Stopp", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=10)
        self.status = ttk.Label(bar, text="", foreground="#666")
        self.status.pack(side="left", padx=10)

        nb = ttk.Notebook(right)
        right.add(nb, weight=3)
        self.nb = nb
        cf = ttk.Frame(nb)
        nb.add(cf, text="Code")
        self.code = tk.Text(cf, wrap="none", font=("DejaVu Sans Mono", 10), bg="#1e1e24", fg="#e6e6e6",
                            insertbackground="white", padx=8, pady=6)
        ys = ttk.Scrollbar(cf, orient="vertical", command=self.code.yview)
        xs = ttk.Scrollbar(cf, orient="horizontal", command=self.code.xview)
        self.code.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        self.code.pack(fill="both", expand=True)
        for tag, color in (("kw", "#ff7ab2"), ("str", "#ffa657"), ("com", "#7f8c98"),
                           ("num", "#d9c97c"), ("defn", "#6bdfff"), ("doc", "#8fbf7f")):
            self.code.tag_configure(tag, foreground=color)

        of = ttk.Frame(nb)
        nb.add(of, text="Ausgabe")
        self.out = tk.Text(of, wrap="word", font=("DejaVu Sans Mono", 10), bg="#101014", fg="#d8f3dc",
                           padx=8, pady=6)
        oys = ttk.Scrollbar(of, orient="vertical", command=self.out.yview)
        self.out.configure(yscrollcommand=oys.set)
        inp = ttk.Frame(of)
        inp.pack(side="bottom", fill="x")
        ttk.Label(inp, text="Eingabe an die Demo (stdin):").pack(side="left", padx=4)
        self.stdin = ttk.Entry(inp)
        self.stdin.pack(side="left", fill="x", expand=True, padx=4, pady=3)
        self.stdin.bind("<Return>", self.send_stdin)
        ttk.Button(inp, text="Senden", command=self.send_stdin).pack(side="left", padx=4)
        ttk.Button(inp, text="Leeren", command=lambda: self.out.delete("1.0", "end")).pack(side="left", padx=4)
        oys.pack(side="right", fill="y")
        self.out.pack(fill="both", expand=True)
        self.out.tag_configure("err", foreground="#ff8787")
        self.out.tag_configure("sys", foreground="#74c0fc")

        self.fill_tree()
        first = next((i for i in self.tree.get_children() for i in self.tree.get_children(i)), None)
        if first:
            self.tree.selection_set(first)
            self.tree.see(first)
        root.after(50, self.poll)
        root.protocol("WM_DELETE_WINDOW", self.quit)

    # ------------------------------------------------------------ Liste
    def fill_tree(self):
        self.tree.delete(*self.tree.get_children())
        f = self.filter.get().lower().strip()
        for g, gname in GROUPS.items():
            items = [m for m in self.demos if m.get("group") == g]
            if f:
                items = [m for m in items if f in (m["title"] + m.get("summary", "") + " ".join(m.get("technik", []))).lower()]
            if not items:
                continue
            gid = self.tree.insert("", "end", text=gname, open=True, tags=("group",))
            for m in sorted(items, key=lambda m: (m.get("order", 99), m["title"])):
                tags = ("missing",) if missing_modules(m) else ()
                self.tree.insert(gid, "end", iid=str(m["file"]), text="   " + m["title"], tags=tags)

    def on_select(self, _=None):
        sel = self.tree.selection()
        if not sel or not sel[0].endswith(".py"):
            return
        meta = next(m for m in self.demos if str(m["file"]) == sel[0])
        self.current = meta
        self.show_info(meta)
        self.show_code(meta["file"])
        self.chk_mic.configure(state="normal" if meta.get("mic") else "disabled")
        if not meta.get("mic"):
            self.use_mic.set(False)

    def show_info(self, m: dict):
        t = self.info
        t.configure(state="normal")
        t.delete("1.0", "end")
        self.links.clear()
        t.insert("end", m["title"] + "\n", "h1")
        t.insert("end", m.get("summary", "").strip() + "\n")
        if m.get("combines"):
            t.insert("end", "Kombiniert: ", "h2")
            t.insert("end", " + ".join(m["combines"]) + "\n")
        if m.get("technik"):
            t.insert("end", "Stichwörter: ", "h2")
            t.insert("end", " · ".join(m["technik"]) + "\n", "dim")
        if m.get("links"):
            t.insert("end", "Weiterlesen:\n", "h2")
            for i, (label, url) in enumerate(m["links"]):
                tag = f"link{i}"
                self.links[tag] = url
                t.insert("end", "  • ")
                t.insert("end", label, ("link", tag))
                t.insert("end", f"   {url}\n", "dim")
                t.tag_bind(tag, "<Button-1>", lambda e, u=url: webbrowser.open(u))
        if m.get("search"):
            t.insert("end", "Suchbegriffe: ", "h2")
            t.insert("end", " · ".join(f"„{s}“" for s in m["search"]) + "\n", "dim")
        t.insert("end", "Voraussetzungen: ", "h2")
        req = m.get("requires", [])
        miss = missing_modules(m)
        if not req:
            t.insert("end", "nur Standardbibliothek/Basis", "ok")
        for r in req:
            t.insert("end", f"{r} {'fehlt' if r in miss else '✓'}   ", "bad" if r in miss else "ok")
        t.insert("end", "\n")
        if miss:
            t.insert("end", f"  Installieren: .venv/bin/pip install {' '.join(miss)}\n", "bad")
        if m.get("download"):
            t.insert("end", "Erster Start: ", "h2")
            t.insert("end", m["download"] + "\n", "dim")
        hints = []
        if m.get("gui"):
            hints.append("öffnet ein eigenes Fenster")
        if m.get("mic"):
            hints.append("ohne Mikrofon mit synthetischer Testaufnahme, Häkchen „mit Mikrofon“ für eigene Stimme")
        if hints:
            t.insert("end", "Hinweis: ", "h2")
            t.insert("end", "; ".join(hints) + "\n", "dim")
        t.configure(state="disabled")

    def show_code(self, path: Path):
        src = path.read_text(encoding="utf-8")
        c = self.code
        c.configure(state="normal")
        c.delete("1.0", "end")
        c.insert("1.0", src)
        # Einfaches Syntax-Highlighting: reicht zum Lesen, kein vollständiger Tokenizer
        rules = [
            ("doc", r'("""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')'),
            ("com", r"#[^\n]*"),
            ("str", r'(?<!")"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\''),
            ("kw", r"\b(" + "|".join(keyword.kwlist) + r")\b"),
            ("num", r"\b\d+(\.\d+)?\b"),
            ("defn", r"(?<=\bdef )\w+|(?<=\bclass )\w+"),
        ]
        for tag, rx in rules:
            for mt in re.finditer(rx, src):
                c.tag_add(tag, f"1.0+{mt.start()}c", f"1.0+{mt.end()}c")
        for tag in ("kw", "num", "defn"):      # in Kommentaren/Strings nicht einfärben
            c.tag_lower(tag)
        c.configure(state="disabled")

    # ------------------------------------------------------------ Prozess
    def start(self):
        m = self.current
        if not m:
            return
        if self.proc and self.proc.poll() is None:
            self.stop()
        cmd = [sys.executable, "-u", str(m["file"])]
        if self.use_mic.get():
            cmd.append("--mic")
        cmd += self.args.get().split()
        self.nb.select(1)
        self.out.insert("end", f"\n$ {' '.join(Path(x).name if i == 1 else x for i, x in enumerate(cmd[1:]))}\n", "sys")
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8")
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, bufsize=1)
        for stream, tag in ((self.proc.stdout, ""), (self.proc.stderr, "err")):
            threading.Thread(target=self.reader, args=(stream, tag), daemon=True).start()
        self.btn_stop.configure(state="normal")
        self.status.configure(text=f"läuft: {m['title']}")

    def reader(self, stream, tag):
        for line in stream:
            self.outq.put((line, tag))

    def send_stdin(self, _=None):
        txt = self.stdin.get()
        self.stdin.delete(0, "end")
        if self.proc and self.proc.poll() is None:
            self.out.insert("end", f"> {txt}\n", "sys")
            try:
                self.proc.stdin.write(txt + "\n")
                self.proc.stdin.flush()
            except BrokenPipeError:
                pass

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(2)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def poll(self):
        try:
            while True:
                line, tag = self.outq.get_nowait()
                # Fortschrittsbalken von Downloads (tqdm, \r) nicht zeilenweise fluten
                line = line.split("\r")[-1]
                self.out.insert("end", line, tag)
                self.out.see("end")
        except queue.Empty:
            pass
        if self.proc and self.proc.poll() is not None and self.btn_stop["state"] == "normal":
            self.out.insert("end", f"[beendet, Rückgabewert {self.proc.returncode}]\n", "sys")
            self.out.see("end")
            self.btn_stop.configure(state="disabled")
            self.status.configure(text="")
        self.root.after(50, self.poll)

    def quit(self):
        self.stop()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
