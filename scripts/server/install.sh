#!/usr/bin/env bash
# Install the omnia-infer gateway into a virtualenv.
#
# Since 0.6 (§2.1/§2.6) an engine's own requirements — vLLM, MLX, diffusers, faster-whisper, a
# llama.cpp build — install into THAT ENGINE's OWN isolated environment, from its checked-in pip
# lock (src/omnia_infer/engines/<kind>/backends/<engine>/locks/), the first time a model needing it is prepared; there is
# no platform-specific extra to choose here any more, and no separate `apple`/`nvidia`/`stt`
# install step.
#
# The [kv] extra (tokenizers, jinja2) is a server's: with it the gateway tokenises prompts itself for
# cache-aware routing (0.19). Omnia's own desktop install never takes it.
#
# Environment: PYTHON (default python3), VENV (default .venv).
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON="${PYTHON:-python3}"
VENV="${VENV:-.venv}"

[ -d "$VENV" ] || "$PYTHON" -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip wheel
"$VENV/bin/pip" install -q -e ".[dev,kv]"

echo "installed into $VENV — next: $VENV/bin/omnia-infer serve, then prepare and choose a"
echo "model through the admin API (an admin token's own GET/POST/PUT /admin/... routes)"
