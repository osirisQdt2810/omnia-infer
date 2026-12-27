"""The whole HTTP path of a refused saturated pool: 429, the one error body with ``queue_full``
and ``reason: "saturated"``, and a ``Retry-After`` header."""

from __future__ import annotations

from fastapi.testclient import TestClient

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.inference.serving.routing.saturation import Saturated
from omnia_infer.server.api.app import ApiApp
from omnia_infer.server.bootstrap.container import Container


def test_a_saturated_pool_answers_429_queue_full_with_retry_after(tmp_path, monkeypatch):
    container = Container(tmp_path)
    ref = ModelRef("busy-model", Mode.GPU)
    monkeypatch.setattr(container.installed_models, "resolve", lambda kind, model, mode: ref)
    monkeypatch.setattr(container.installed_models, "ensure", lambda ref: None)

    async def forward(ref, method, path, body, headers):
        raise Saturated("every replica of 'busy-model' has 8 or more requests waiting")

    monkeypatch.setattr(container.model_manager, "forward", forward)
    token = container.tokens.issue("saturation-check")
    with TestClient(ApiApp(container).build()) as client:
        response = client.post("/v1/chat/completions",
                               headers={"Authorization": f"Bearer {token}"},
                               json={"model": "busy-model",
                                     "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "5"
    error = response.json()["error"]
    assert (error["code"], error["type"], error["reason"]) == ("queue_full", "queue_full",
                                                               "saturated")
    assert "8 or more requests waiting" in error["message"]
