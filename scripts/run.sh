#!/usr/bin/env bash
# Run the gateway in the foreground. systemd (deploy/systemd) runs this too.
#   scripts/run.sh configs/nvidia-24gb.toml    a hand-written config
#   scripts/run.sh                             this folder's own config.toml (omnia-infer init)
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-${OMNIA_INFER_CONFIG:-${OMNIA_LLM_CONFIG:-}}}"
if [ -n "$CONFIG" ]; then
  exec "${VENV:-.venv}/bin/omnia-infer" serve -c "$CONFIG"
fi
# A managed home: its config.toml holds the mode and the models chosen for it.
exec "${VENV:-.venv}/bin/omnia-infer" serve
