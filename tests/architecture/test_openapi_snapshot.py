"""``docs/openapi.json`` is the contract Omnia's client and remote operators read; it drifts
the moment a route or a schema changes without ``omnia-infer openapi > docs/openapi.json``
being re-run, and this is where that drift is caught."""

from __future__ import annotations

import json
from pathlib import Path

from omnia_infer.server.api.app import ApiApp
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
    installs, what runs) may leak into it."""
    other = tmp_path / "another-home"
    assert _generate(tmp_path) == _generate(other)


def test_health_is_in_the_contract_with_its_version():
    """``GET /health`` is open and says the server's version: Omnia reads it to tell a learner
    plainly that a server is too old."""
    checked_in = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    response = checked_in["paths"]["/health"]["get"]["responses"]["200"]
    schema_ref = response["content"]["application/json"]["schema"]["$ref"]
    schema = checked_in["components"]["schemas"][schema_ref.rsplit("/", 1)[-1]]
    assert set(schema["required"]) == {"status", "version"}


def test_every_model_route_documents_its_retryable_503():
    """``engine_busy`` and the other "not now" codes are part of the contract a client reads."""
    checked_in = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    for path in ("/v1/chat/completions", "/v1/completions", "/v1/embeddings",
                 "/v1/audio/transcriptions", "/v1/audio/speech", "/v1/images/generations"):
        description = checked_in["paths"][path]["post"]["responses"]["503"]["description"]
        assert "engine_busy" in description and "Retry-After" in description, path


def test_every_model_route_documents_the_mode_header_and_model_not_installed():
    """The mode travels in ``X-Omnia-Mode``, never in ``model``: every model route says so, and
    says what a mode the model is not installed in answers."""
    checked_in = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    for path in ("/v1/chat/completions", "/v1/completions", "/v1/embeddings",
                 "/v1/audio/transcriptions", "/v1/audio/speech", "/v1/images/generations"):
        operation = checked_in["paths"][path]["post"]
        headers = [p for p in operation.get("parameters", []) if p["in"] == "header"]
        assert [h["name"] for h in headers] == ["X-Omnia-Mode"], path
        assert "model_not_installed" in operation["responses"]["404"]["description"], path


def test_installed_models_replace_the_selection():
    checked_in = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert "/admin/selection" not in checked_in["paths"]
    fetch = checked_in["paths"]["/admin/models/{model_id}/fetch"]["post"]
    assert "202" in fetch["responses"]
    schemas = checked_in["components"]["schemas"]
    assert {"supported", "installed", "loaded", "device", "offload"} <= set(
        schemas["ModelModeState"]["properties"])
    assert "served" not in schemas["ModelModeState"]["properties"]
    assert {"modes", "loaded_modes"} <= set(schemas["ModelObject"]["properties"])
    assert "can_manage" in schemas["LibraryListing"]["properties"]
    assert "freed_mib" in schemas["Job"]["properties"]
    assert not {"Selection", "SelectionUpdate", "ModelChoice"} & set(schemas)


def test_a_model_says_its_context_window():
    """0.8.2: ``/v1/models`` and each admin mode say how many tokens one request may hold, so
    a client sizes ``max_tokens`` from the model instead of guessing."""
    schemas = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["components"]["schemas"]
    assert {"context_tokens", "max_output_tokens"} <= set(schemas["ModelObject"]["properties"])
    assert "context_tokens" in schemas["ModelModeState"]["properties"]


def test_metrics_is_in_the_contract_as_text():
    """0.9: ``GET /metrics`` answers Prometheus text, to any valid token."""
    checked_in = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    response = checked_in["paths"]["/metrics"]["get"]["responses"]["200"]
    assert set(response["content"]) == {"text/plain"}


def test_status_lists_each_replica_launch():
    """``GET /admin/status`` lists each replica: where it runs, its port and the (masked) argv
    it was started with (0.10, additive)."""
    schemas = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["components"]["schemas"]
    replica = schemas["ReplicaStatus"]["properties"]
    assert {"device", "port", "argv", "in_flight", "running", "starting"} <= set(replica)
    assert "replicas" in schemas["WorkerStatus"]["properties"]
