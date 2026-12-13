"""The HTTP surface keeps 1.0's promise (docs/architecture.md D38): ``docs/openapi.json`` (the
surface now) is a superset of ``contracts/http/v1/openapi.json`` (the 1.0.0 baseline). Every
path and method stays, and each operation keeps its contract: it requires no body it did not,
keeps every request and response media type with the same schema shape, and every response
status (FastAPI's generic 422 aside: the server answers 400), and every parameter, the path's
own with the operation's (none newly required). Every schema stays (those only the generic 422
uses aside), none loses a property, changes one's type or its own constraints, or loses an enum
value anywhere, and a request's schema gains no enum where it had none; a schema a request
sends never requires more, and one a response returns never guarantees less. Every route keeps
its scope or stays public (``contracts/http/v1/scopes.json``), and every error code keeps every
HTTP status it is answered with (``contracts/http/v1/error_codes.json``; the responses built
outside a failure class read the one table, ``STATUS_OF``). New paths, operations, schemas,
optional fields, media types, codes and enum values are allowed. Each rule also proves, on a
planted change, that it reports it."""

from __future__ import annotations

import copy
import importlib
import json
from pathlib import Path

from omnia_infer.core.errors import InferFailure

ROOT = Path(__file__).resolve().parents[2]
HTTP = ROOT / "contracts" / "http" / "v1"
BASELINE = json.loads((HTTP / "openapi.json").read_text("utf-8"))
CURRENT = json.loads((ROOT / "docs" / "openapi.json").read_text("utf-8"))
CODES = json.loads((HTTP / "error_codes.json").read_text("utf-8"))
SCOPES = json.loads((HTTP / "scopes.json").read_text("utf-8"))
#: Words, not shapes: free to change.
PROSE = frozenset({"title", "description", "summary", "examples", "example", "operationId"})
#: A status FastAPI documents for every route with a body, which the server never sends (it
#: answers a request it cannot read with 400 ``bad_request``): free to go from the document.
GENERIC = frozenset({"422"})
#: The keys of a Path Item that are operations (the rest: its parameters, summary, ...).
METHODS = frozenset({"get", "put", "post", "delete", "options", "head", "patch", "trace"})
#: A schema's keys compared one by one (the rest of a component, its own constraints, whole).
FIELDS = frozenset({"properties", "required", "enum"})
#: Where the failures a route may answer with are defined.
FAILURE_MODULES = ("omnia_infer.core.errors", "omnia_infer.server.services.failures",
                   "omnia_infer.server.services.jobs.board")


def _shape(schema):
    """``schema`` without its prose, recursively, enums apart (they may only grow)."""
    if isinstance(schema, dict):
        return {k: _shape(v) for k, v in schema.items() if k not in PROSE and k != "enum"}
    if isinstance(schema, list):
        return [_shape(v) for v in schema]
    return schema


def _enums(schema, at: str = "") -> dict[str, set]:
    """Every enum in ``schema``, by where it is (``properties.kind``, ``items``, ...)."""
    found: dict[str, set] = {}
    if isinstance(schema, dict):
        if "enum" in schema:
            found[at or "."] = set(map(json.dumps, schema["enum"]))
        for key, value in schema.items():
            if key not in PROSE and key != "enum":
                found |= _enums(value, f"{at}.{key}" if at else key)
    elif isinstance(schema, list):
        for index, value in enumerate(schema):
            found |= _enums(value, f"{at}[{index}]")
    return found


def _enum_broken(where: str, old, new, request: bool) -> list[str]:
    """An enum that lost a value; for a request, also one where there was none (a value the
    client sends may be refused now)."""
    found = []
    old_enums, new_enums = _enums(old), _enums(new)
    for at, values in old_enums.items():
        if at in new_enums and not values <= new_enums[at]:
            found.append(f"{where} lost an enum value at {at}")
    if request:
        found += [f"{where} restricts {at} to an enum" for at in new_enums
                  if at not in old_enums]
    return found


def _operations(methods: dict):
    """A Path Item's operations, each with its effective parameters (the path's, overridden by
    the operation's own, keyed by ``(in, name)``)."""
    shared = {(p.get("in"), p.get("name")): p for p in methods.get("parameters", [])}
    for method, operation in methods.items():
        if method in METHODS:
            own = {(p.get("in"), p.get("name")): p for p in operation.get("parameters", [])}
            yield method, operation, {**shared, **own}


def _refs(node) -> set[str]:
    """The schema names ``node`` refers to, directly."""
    found: set[str] = set()
    if isinstance(node, dict):
        ref = node.get("$ref", "")
        if ref.startswith("#/components/schemas/"):
            found.add(ref.rsplit("/", 1)[1])
        for value in node.values():
            found |= _refs(value)
    elif isinstance(node, list):
        for value in node:
            found |= _refs(value)
    return found


def _reachable(spec: dict, side: str, statuses: str = "kept") -> set[str]:
    """Every schema a request (``requestBody``) or a response (``responses``: of the statuses
    ``kept``, else only the ``generic`` 422s) carries, through every reference."""
    schemas = spec.get("components", {}).get("schemas", {})
    todo = set()
    for methods in spec.get("paths", {}).values():
        for _method, operation, _params in _operations(methods):
            part = operation.get(side, {})
            if side == "responses":
                part = {k: v for k, v in part.items() if (k in GENERIC) == (statuses != "kept")}
            todo |= _refs(part)
    seen: set[str] = set()
    while todo:
        name = todo.pop()
        if name not in seen:
            seen.add(name)
            todo |= _refs(schemas.get(name, {}))
    return seen


def _content_broken(where: str, old: dict, new: dict, response: bool) -> list[str]:
    """How ``new`` (a media type's content) breaks ``old``'s: a referenced schema must stay the
    same one; an inline object keeps each property (same shape) and, for a response, every
    guarantee (for a request, requires nothing more); anything else is compared whole."""
    old_schema, new_schema = old.get("schema", {}), new.get("schema", {})
    found = _enum_broken(where, old_schema, new_schema, request=not response)
    if "properties" not in old_schema or "properties" not in new_schema:
        return found + ([] if _shape(new_schema) == _shape(old_schema) else [f"{where} changed"])
    for prop, shape in old_schema["properties"].items():
        if prop not in new_schema["properties"]:
            found.append(f"{where} lost {prop}")
        elif _shape(new_schema["properties"][prop]) != _shape(shape):
            found.append(f"{where} changed {prop}")
    old_required, new_required = set(old_schema.get("required", [])), set(
        new_schema.get("required", []))
    if response and old_required - new_required:
        found.append(f"{where} no longer guarantees {sorted(old_required - new_required)}")
    if not response and new_required - old_required:
        found.append(f"{where} now requires {sorted(new_required - old_required)}")
    return found


def _broken_operation(where: str, old: dict, new: dict, old_params: dict,
                      new_params: dict) -> list[str]:
    found = []
    for key, param in old_params.items():
        kept = new_params.get(key)
        if kept is None:
            found.append(f"{where} no longer takes the {key[0]} parameter {key[1]}")
            continue
        found += _enum_broken(f"{where}'s {key[0]} parameter {key[1]}", param.get("schema", {}),
                              kept.get("schema", {}), request=True)
        if _shape(kept.get("schema", {})) != _shape(param.get("schema", {})):
            found.append(f"{where} changed its {key[0]} parameter {key[1]}")
        elif kept.get("required") and not param.get("required"):
            found.append(f"{where} now requires its {key[0]} parameter {key[1]}")
    for key, param in new_params.items():
        if key not in old_params and param.get("required"):
            found.append(f"{where} now requires a new {key[0]} parameter {key[1]}")
    old_body, new_body = old.get("requestBody"), new.get("requestBody")
    if new_body and new_body.get("required") and not (old_body and old_body.get("required")):
        found.append(f"{where} now requires a body")
    for media, content in ((old_body or {}).get("content") or {}).items():
        kept = ((new_body or {}).get("content") or {}).get(media)
        if kept is None:
            found.append(f"{where} no longer takes {media}")
        else:
            found += _content_broken(f"{where}'s {media} body", content, kept, response=False)
    for status, response in old.get("responses", {}).items():
        if status in GENERIC:
            continue
        now = new.get("responses", {}).get(status)
        if now is None:
            found.append(f"{where} no longer answers {status}")
            continue
        for media, content in (response.get("content") or {}).items():
            kept = (now.get("content") or {}).get(media)
            if kept is None:
                found.append(f"{where} {status} no longer answers {media}")
            else:
                found += _content_broken(f"{where} {status}'s {media} body", content, kept,
                                         response=True)
    return found


def broken(baseline: dict, current: dict) -> list[str]:
    """Every way ``current`` breaks a client of ``baseline``; none: compatible."""
    found = []
    for path, methods in baseline.get("paths", {}).items():
        now = {method: (operation, params) for method, operation, params
               in _operations(current.get("paths", {}).get(path, {}))}
        for method, operation, params in _operations(methods):
            if method not in now:
                found.append(f"{method.upper()} {path} is gone")
            else:
                found += _broken_operation(f"{method.upper()} {path}", operation, now[method][0],
                                           params, now[method][1])
    requests, responses = _reachable(baseline, "requestBody"), _reachable(baseline, "responses")
    generic = _reachable(baseline, "responses", "generic") - requests - responses
    old_schemas = baseline.get("components", {}).get("schemas", {})
    new_schemas = current.get("components", {}).get("schemas", {})
    for name, old in old_schemas.items():
        new = new_schemas.get(name)
        if new is None:
            if name not in generic:
                found.append(f"schema {name} is gone")
            continue
        own = {k: v for k, v in old.items() if k not in FIELDS}
        if _shape(own) != _shape({k: v for k, v in new.items() if k not in FIELDS}):
            found.append(f"{name} changed its own constraints")
        for prop, old_prop in old.get("properties", {}).items():
            new_prop = new.get("properties", {}).get(prop)
            if new_prop is None:
                found.append(f"{name}.{prop} is gone")
            else:
                found += _enum_broken(f"{name}.{prop}", old_prop, new_prop,
                                      request=name in requests)
                if _shape(new_prop) != _shape(old_prop):
                    found.append(f"{name}.{prop} changed its type")
        old_required, new_required = set(old.get("required", [])), set(new.get("required", []))
        if (name in requests or name not in responses) and new_required - old_required:
            found.append(f"{name} now requires {sorted(new_required - old_required)}")
        if name in responses and old_required - new_required:
            found.append(f"{name} no longer guarantees {sorted(old_required - new_required)}")
        found += _enum_broken(name, {"enum": old["enum"]} if "enum" in old else {},
                              {"enum": new["enum"]} if "enum" in new else {},
                              request=name in requests)
    return found


def emitted_statuses() -> dict[str, set[int]]:
    """Every error code, with every HTTP status a failure class answers it with."""
    for module in FAILURE_MODULES:
        importlib.import_module(module)
    found: dict[str, set[int]] = {}
    todo = list(InferFailure.__subclasses__())
    classes = [InferFailure]
    while todo:
        cls = todo.pop()
        classes.append(cls)
        todo += cls.__subclasses__()
    for cls in classes:
        try:
            status = cls.__new__(cls).status  # no __init__: the class's own status
        except Exception:  # noqa: BLE001 - a relayed status (RemoteFailure): not its own
            continue
        found.setdefault(cls.code, set()).add(status)
    from omnia_infer.client.errors import STATUS_OF

    for code, status in STATUS_OF.items():
        found.setdefault(code, set()).add(status)
    return found


def scopes_of(spec: dict) -> dict[str, str]:
    """Each operation of ``spec`` -> the permission a token needs for it (``public``: none,
    the guard lets it through without a token)."""
    from omnia_infer.server.api.policy.access import AccessGuard
    from omnia_infer.server.api.policy.scopes import ScopePolicy

    return {f"{method.upper()} {path}": "public" if path in AccessGuard.OPEN_PATHS
            else ScopePolicy.scope_for(method, path).value
            for path, methods in spec.get("paths", {}).items()
            for method, _operation, _params in _operations(methods)}


def test_the_surface_is_a_superset_of_the_1_0_baseline():
    assert broken(BASELINE, CURRENT) == []


def test_the_baseline_is_1_0s():
    assert BASELINE["info"]["version"].split(".")[0] == "1"


def test_every_1_0_error_code_keeps_every_status_it_is_answered_with():
    now = emitted_statuses()
    assert {code: sorted(now.get(code, set()) & set(statuses))
            for code, statuses in CODES.items()} == CODES
    assert CODES["queue_full"] == [429, 503]


def test_every_1_0_route_keeps_its_scope():
    assert {route: scope for route, scope in scopes_of(BASELINE).items()} == SCOPES
    assert SCOPES["GET /health"] == "public" and SCOPES["GET /metrics"] != "public"


def test_a_failure_response_built_outside_a_failure_class_reads_the_status_table():
    """Review: the statuses frozen above are the ones answered: no response is built with a
    literal status (``ErrorResponse(429, ...)``) the table could drift from."""
    import re

    literal = re.compile(r"ErrorResponse\(\s*\d")
    found = [str(path.relative_to(ROOT)) for path in (ROOT / "src").rglob("*.py")
             if literal.search(path.read_text("utf-8"))]
    assert found == []


def test_each_break_is_reported():
    """Planted: a path gone, a property gone, a type changed, a request field newly required,
    a response field no longer guaranteed, an enum value gone, a body newly required, a media
    type gone, a status gone; and the changes allowed (new paths, properties, prose) report
    nothing."""
    schemas = BASELINE["components"]["schemas"]
    requests, responses = _reachable(BASELINE, "requestBody"), _reachable(BASELINE, "responses")
    sent = next(n for n in sorted(requests) if schemas[n].get("properties"))
    returned = next(n for n in sorted(responses - requests) if schemas[n].get("required"))
    prop = next(iter(schemas[sent]["properties"]))
    path = next(iter(BASELINE["paths"]))
    with_body = next((p, m) for p, ms in BASELINE["paths"].items() for m, o in ms.items()
                     if (o.get("requestBody") or {}).get("content"))
    no_body = next((p, m) for p, ms in BASELINE["paths"].items() for m, o in ms.items()
                   if "requestBody" not in o)

    def planted(change) -> list[str]:
        current = copy.deepcopy(BASELINE)
        change(current)
        return broken(BASELINE, current)

    def schema(c, name):
        return c["components"]["schemas"][name]

    assert planted(lambda c: c["paths"].pop(path))
    assert planted(lambda c: schema(c, sent)["properties"].pop(prop))
    assert planted(lambda c: schema(c, sent)["properties"].__setitem__(
        prop, {"type": "boolean" if schema(c, sent)["properties"][prop].get(
            "type") != "boolean" else "string"}))
    assert planted(lambda c: schema(c, sent).__setitem__(
        "required", [*schema(c, sent).get("required", []), "new_field"]))
    assert planted(lambda c: schema(c, returned).__setitem__("required", []))
    with_enum = next((n for n, s in schemas.items() if s.get("enum")), None)
    if with_enum is not None:
        assert planted(lambda c: schema(c, with_enum)["enum"].pop())
    assert planted(lambda c: c["paths"][no_body[0]][no_body[1]].__setitem__(
        "requestBody", {"required": True, "content": {"application/json": {}}}))
    assert planted(lambda c: c["paths"][with_body[0]][with_body[1]]["requestBody"][
        "content"].clear())
    assert planted(lambda c: c["paths"][path][next(iter(c["paths"][path]))][
        "responses"].clear())
    assert planted(lambda c: c["paths"][path][next(iter(c["paths"][path]))].setdefault(
        "parameters", []).append({"in": "query", "name": "new", "required": True,
                                  "schema": {"type": "string"}}))
    with_param = next((p, m) for p, ms in BASELINE["paths"].items() for m, o in ms.items()
                      if o.get("parameters"))
    assert planted(lambda c: c["paths"][with_param[0]][with_param[1]]["parameters"].clear())

    def grown(c):
        body = c["paths"]["/admin/gateway/recycle"]["post"]["responses"]["202"]["content"][
            "application/json"]["schema"]
        body["properties"]["more"] = {"type": "string"}
    assert planted(grown) == []

    def shrunk(c):
        body = c["paths"]["/admin/gateway/recycle"]["post"]["responses"]["202"]["content"][
            "application/json"]["schema"]
        body["required"] = []
    assert planted(shrunk)

    def restricted(c):  # review: a request form's value refused now
        form = c["paths"]["/v1/audio/transcriptions"]["post"]["requestBody"]["content"][
            "multipart/form-data"]["schema"]
        form["properties"]["response_format"]["enum"] = ["json"]
    assert planted(restricted)

    def moved(c):  # review: a parameter moved to its Path Item: the same request
        operation = c["paths"][with_param[0]][with_param[1]]
        c["paths"][with_param[0]]["parameters"] = operation.pop("parameters")
    assert planted(moved) == []

    def constrained(c):  # review: a body with only the required fields refused now
        schema(c, "SpeechRequest")["minProperties"] = 3
    assert planted(constrained)

    def generic_gone(c):  # review: the 422s and the schemas only they use, gone
        for methods in c["paths"].values():
            for operation in methods.values():
                operation.get("responses", {}).pop("422", None)
        for name in ("HTTPValidationError", "ValidationError"):
            c["components"]["schemas"].pop(name)
    assert planted(generic_gone) == []
    assert planted(lambda c: c["components"]["schemas"].pop("SpeechRequest"))

    def allowed(c):
        c["paths"]["/v1/new"] = {"get": {}}
        schema(c, sent)["properties"]["new_field"] = {"type": "string"}
        schema(c, sent)["description"] = "reworded"
        schema(c, returned)["required"] = [*schema(c, returned)["required"], "extra"]
    assert planted(allowed) == []
