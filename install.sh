#!/usr/bin/env bash
# Richtet die Sprachdemos ein: venv, Python-Pakete, Modelle. Mehrfach aufrufbar.
#
#   ./install.sh                 Pakete + alle Modelle (~7,3 GB Download)
#   ./install.sh --basis         Pakete + Basismodelle (~1,5 GB), große lädt die jeweilige Demo bei Bedarf
#   ./install.sh --ohne-modelle  nur Pakete
#
# Systempakete (Debian/Ubuntu):
#   sudo apt install python3-venv python3-tk libportaudio2 cmake g++
#
# Nicht im Repositorium: der ältere Prototyp archive/termin. Ohne ihn laufen die Demos
# a8_termin_prototyp und k_hybrid nicht, und in k_nlu_vergleich erkennt die Regex-Zeile nichts.
set -euo pipefail
cd "$(dirname "$0")"

MODELLE=alle
case "${1:-}" in
    "") ;;
    --basis) MODELLE=basis ;;
    --ohne-modelle) MODELLE= ;;
    *) sed -n '2,13s/^# \{0,1\}//p' "$0"; [[ "$1" == -h || "$1" == --help ]] && exit 0 || exit 2 ;;
esac

PY=.venv/bin/python
[ -x "$PY" ] || python3 -m venv .venv
"$PY" -m pip install --upgrade pip
# torch zuerst und nur als CPU-Build (spart ~2 GB CUDA-Bibliotheken); sonst zieht setfit den CUDA-Build
"$PY" -m pip install "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu
"$PY" -m pip install -r requirements.txt
# llama-cpp-python wird aus dem Quelltext gebaut (einige Minuten, braucht cmake und g++)
CMAKE_ARGS="-DGGML_NATIVE=ON" "$PY" -m pip install "llama-cpp-python==0.3.38" \
    || echo "WARNUNG: llama-cpp-python nicht gebaut – die LLM-Demo nutzt dann Ollama"
"$PY" -c "import tkinter" 2>/dev/null || echo "WARNUNG: tkinter fehlt – sudo apt install python3-tk"

[ -z "$MODELLE" ] || "$PY" download_models.py "$MODELLE"
echo "Fertig. Start: ./start.sh"
