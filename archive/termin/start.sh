#!/usr/bin/env bash
# Startet den Telefonassistenten: venv anlegen, ggf. Pakete installieren, Stimme laden, app.py starten.
# Argumente werden an app.py durchgereicht, z.B.:  ./start.sh --no-mic -M base
# Systempakete (Debian/Ubuntu): python3-venv python3-tk libportaudio2
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
VENV=.venv
VOICE=de_DE-thorsten-medium

if [ ! -x "$VENV/bin/python" ]; then
    echo ">> Lege virtuelle Umgebung $VENV an"
    "$PY" -m venv "$VENV"
fi
VPY="$VENV/bin/python"

# Pakete nur installieren, wenn sich requirements.txt seit der letzten Installation geändert hat
if ! cmp -s requirements.txt "$VENV/requirements.installed"; then
    echo ">> Installiere Pakete aus requirements.txt"
    "$VPY" -m pip install -q --upgrade pip || true
    "$VPY" -m pip install -r requirements.txt
    cp requirements.txt "$VENV/requirements.installed"
fi

# Standardstimme nach ./voices laden, falls in keinem Suchpfad von tts.py vorhanden
if [ ! -f "$HOME/.greetmate/piper_voices/$VOICE.onnx" ] && \
   [ ! -f "$HOME/.local/share/piper/$VOICE.onnx" ] && \
   [ ! -f "voices/$VOICE.onnx" ]; then
    echo ">> Lade Piper-Stimme $VOICE"
    mkdir -p voices
    "$VPY" -m piper.download_voices --download-dir voices "$VOICE"
fi

"$VPY" -c "import tkinter" 2>/dev/null || { echo "!! tkinter fehlt – bitte python3-tk installieren"; exit 1; }

exec "$VPY" app.py "$@"
