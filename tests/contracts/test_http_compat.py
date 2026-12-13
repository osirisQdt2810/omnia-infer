"""The HTTP surface keeps 1.0's promise (docs/architecture.md D38): ``docs/openapi.json`` (the
surface now) is a superset of ``contracts/http/v1/openapi.json`` (the 1.0.0 baseline): every
path and method stays, every schema stays, none loses a property or changes one's type, and none
requires more than it did; and every error code of ``contracts/http/v1/error_codes.json`` stays,
with its HTTP status. New paths, schemas, properties, codes and enum values are allowed. Each
check also proves, on a planted change, that it reports it."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from omnia_infer.client.errors import STATUS_OF, ErrorCode

ROOT = Path(__file__).resolve().parents[2]
BASELINE = json.loads((ROOT / "contracts" / "http" / "v1" / "openapi.json").read_text("utf-8"))
CURRENT = json.loads((ROOT / "docs" / "openapi.json").read_text("utf-8"))
CODES = json.loads((ROOT / "contracts" / "http" / "v1" / "error_codes.json").read_text("utf-8"))
#: Words, not shapes: free to change.
PROSE = frozenset({"title", "description", "summary", "examples", "example"})


def _shape(schema):
    """``schema`` without its prose, recursively, enums apart (they may only grow)."""
    if isinstance(schema, dict):
        return {k: _shape(v) for k, v in schema.items() if k not in PROSE and k != "enum"}
    if isinstance(schema, list):
        return [_shape(v) for v in schema]
    return schema


def _broken(baseline: dict, current: dict) -> list[str]:
    """Every way ``current`` breaks a client of ``baseline``; none: compatible."""
    found = []
    for path, methods in baseline.get("paths", {}).items():
        for method in methods:
            if method not in current.get("paths", {}).get(path, {}):
                found.append(f"{method.upper()} {path} is gone")
    old_schemas = baseline.get("components", {}).get("schemas", {})
    new_schemas = current.get("components", {}).get("schemas", {})
    for name, old in old_schemas.items():
        new = new_schemas.get(name)
        if new is None:
            found.append(f"schema {name} is gone")
            continue
        for prop, old_prop in old.get("properties", {}).items():
            new_prop = new.get("properties", {}).get(prop)
            if new_prop is None:
                found.append(f"{name}.{prop} is gone")
            elif _shape(new_prop) != _shape(old_prop):
                found.append(f"{name}.{prop} changed its type")
            elif not set(old_prop.get("enum", [])) <= set(new_prop.get("enum", old_prop.get(
                    "enum", []))):
                found.append(f"{name}.{prop} lost an enum value")
        added = set(new.get("required", [])) - set(old.get("required", []))
        if added:
            found.append(f"{name} now requires {sorted(added)}")
        if not set(old.get("enum", [])) <= set(new.get("enum", old.get("enum", []))):
            found.append(f"{name} lost an enum value")
    return found


def test_the_surface_is_a_superset_of_the_1_0_baseline():
    assert _broken(BASELINE, CURRENT) == []


def test_the_baseline_is_1_0s():
    assert BASELINE["info"]["version"].split(".")[0] == "1"


def test_every_1_0_error_code_stays_with_its_status():
    now = {v: STATUS_OF[v] for k, v in vars(ErrorCode).items() if k.isupper()}
    assert {code: now.get(code) for code in CODES} == CODES


def test_each_break_is_reported():
    """Planted: a path gone, a property gone, a type changed, a field newly required, an enum
    value gone; and the changes allowed (new paths, properties, prose) report nothing."""
    name = next(n for n, s in BASELINE["components"]["schemas"].items()
                if s.get("properties") and s.get("type") == "object")
    prop = next(iter(BASELINE["components"]["schemas"][name]["properties"]))
    path = next(iter(BASELINE["paths"]))

    def planted(change) -> list[str]:
        current = copy.deepcopy(BASELINE)
        change(current)
        return _broken(BASELINE, current)

    assert planted(lambda c: c["paths"].pop(path))
    assert planted(lambda c: c["components"]["schemas"][name]["properties"].pop(prop))
    assert planted(lambda c: c["components"]["schemas"][name]["properties"].__setitem__(
        prop, {"type": "boolean" if c["components"]["schemas"][name]["properties"][prop].get(
            "type") != "boolean" else "string"}))
    assert planted(lambda c: c["components"]["schemas"][name].__setitem__(
        "required", [*c["components"]["schemas"][name].get("required", []), "new_field"]))
    with_enum = next((n for n, s in BASELINE["components"]["schemas"].items() if s.get("enum")),
                     None)
    if with_enum is not None:
        assert planted(lambda c: c["components"]["schemas"][with_enum]["enum"].pop())

    def allowed(c):
        c["paths"]["/v1/new"] = {"get": {}}
        c["components"]["schemas"][name]["properties"]["new_field"] = {"type": "string"}
        c["components"]["schemas"][name]["description"] = "reworded"
    assert planted(allowed) == []
