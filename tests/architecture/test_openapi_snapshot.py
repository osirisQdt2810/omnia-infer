"""``docs/openapi.json`` is the contract Omnia's client and remote operators read; it drifts
the moment a route or a schema changes without ``omnia-infer openapi > docs/openapi.json``
being re-run, and this is where that drift is caught."""

from __future__ import annotations

import json
from pathlib import Path

from omnia_infer.server.api import ApiApp
from omnia_infer.server.bootstrap.container import Container

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "docs" / "openapi.json"


def _generate(tmp_path) -> dict:
    return ApiApp(Container(tmp_path)).build().openapi()


def test_openapi_snapshot(tmp_path):
    checked_in = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert _generate(tmp_path) == checked_in, (
        "docs/openapi.json is stale: run `omnia-infer openapi > docs/openapi.json` and "
        "commit the result")


def test_openapi_is_the_same_regardless_of_which_home_built_it(tmp_path):
    """The schema is the code's own contract; nothing about a particular home's state (its
    selection, its installs) may leak into it."""
    other = tmp_path / "another-home"
    assert _generate(tmp_path) == _generate(other)
