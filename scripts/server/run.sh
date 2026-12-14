#!/usr/bin/env bash
# Run the gateway in the foreground. systemd (deploy/systemd) runs this too.
#   scripts/server/run.sh /path/to/a/home    serve that home (its config.toml, tokens, state)
#   scripts/server/run.sh                    this checkout's own home
set -euo pipefail
cd "$(dirname "$0")/../.."
HOME_DIR="${1:-${OMNIA_INFER_HOME:-}}"
if [ -n "$HOME_DIR" ]; then
  exec "${VENV:-.venv}/bin/omnia-infer" serve --home "$HOME_DIR"
fi
exec "${VENV:-.venv}/bin/omnia-infer" serve
