#!/usr/bin/env bash
# Startet den Demo-Browser. Beim ersten Aufruf installiert install.sh die Pakete; fehlende
# Modelle lädt dann die jeweilige Demo. Alles vorab laden: ./install.sh
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || ./install.sh --basis
exec .venv/bin/python app.py "$@"
