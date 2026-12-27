"""``TelemetryMiddleware``: every response carries the request's id (the guard's refusals
included); each request is counted under its route template and logged once; a stream records
its first chunk and how it ended; a disconnect is recorded and re-raised."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.server.api.app import ApiApp
from omnia_infer.server.api.telemetry import RouteLabel, TelemetryMiddleware
from omnia_infer.server.bootstrap.container import Container
from omnia_infer.server.services.metrics import GatewayMetrics

HEX_ID = re.compile(r"[0-9a-f]{32}")


@pytest.fixture
def gateway(tmp_path):
    container = Container(tmp_path)
    with TestClient(ApiApp(container).build()) as client:
        yield client, container


class TestTheIdIsOnEveryResponse:
    def test_on_a_200(self, gateway):
        client, _container = gateway
        assert HEX_ID.fullmatch(client.get("/health").headers["x-request-id"])

    def test_on_a_401(self, gateway):
        client, _container = gateway
        response = client.get("/v1/models")
        assert response.status_code == 401
        assert HEX_ID.fullmatch(response.headers["x-request-id"])

    def test_on_a_404(self, gateway):
        client, container = gateway
        token = container.tokens.issue("t", admin=True)
        response = client.get("/nowhere", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 404
        assert HEX_ID.fullmatch(response.headers["x-request-id"])

    def test_on_a_429(self, gateway):
        client, container = gateway
        container.lockout._blocked_until["testclient"] = time.monotonic() + 60
        response = client.get("/v1/models")
        assert response.status_code == 429
        assert HEX_ID.fullmatch(response.headers["x-request-id"])

    def test_a_valid_incoming_id_is_kept_and_an_unsafe_one_replaced(self, gateway):
        client, _container = gateway
        kept = client.get("/health", headers={"X-Request-Id": "bench-run1-7"})
        assert kept.headers["x-request-id"] == "bench-run1-7"
        replaced = client.get("/health", headers={"X-Request-Id": "a b"})
        assert HEX_ID.fullmatch(replaced.headers["x-request-id"])


class TestTheRouteLabel:
    def test_a_refused_request_is_counted_under_its_template(self, gateway):
        client, container = gateway
        client.get("/admin/models/some-model")
        text = container.metrics.render()
        assert ('omnia_infer_requests_total{route="/admin/models/{model_id}",method="GET",'
                'status="401",model="",mode=""} 1.0') in text

    def test_an_unknown_path_is_unmatched(self, gateway):
        client, container = gateway
        client.get("/secret/path/42")
        assert 'route="unmatched",method="GET",status="401"' in container.metrics.render()


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 1.0
        return self.now


def _tiny(metrics):
    app = FastAPI()

    @app.get("/stream")
    async def stream():
        async def chunks():
            yield b"data: one\n\n"
            yield b"data: two\n\n"

        return StreamingResponse(chunks(), media_type="text/event-stream")

    @app.get("/plain")
    async def plain():
        return {"ok": True}

    @app.get("/broken")
    async def broken():
        raise RuntimeError("a bug")

    app.add_middleware(TelemetryMiddleware, metrics=metrics, routes=RouteLabel(app),
                       clock=FakeClock())
    return app


def test_a_stream_records_its_first_chunk_and_completes():
    registry = MetricRegistry()
    with TestClient(_tiny(GatewayMetrics(registry, "t"))) as client:
        assert client.get("/stream").text == "data: one\n\ndata: two\n\n"
    text = registry.render()
    assert 'omnia_infer_first_chunk_seconds_count{model="",mode=""} 1.0' in text
    assert 'omnia_infer_stream_seconds_count{model="",mode="",outcome="completed"} 1.0' in text


def test_a_plain_reply_records_no_stream():
    registry = MetricRegistry()
    with TestClient(_tiny(GatewayMetrics(registry, "t"))) as client:
        client.get("/plain")
    text = registry.render()
    assert 'route="/plain",method="GET",status="200"' in text
    assert "omnia_infer_stream_seconds_count" not in text


async def test_a_client_gone_mid_stream_is_disconnected_and_re_raised():
    registry = MetricRegistry()
    app = _tiny(GatewayMetrics(registry, "t"))
    sent = []

    async def receive():
        await asyncio.sleep(10)
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and sent:
            raise OSError("the client went away")
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET",
             "scheme": "http", "path": "/stream", "raw_path": b"/stream", "query_string": b"",
             "root_path": "", "headers": [], "client": ("127.0.0.1", 5000),
             "server": ("127.0.0.1", 8721)}
    with pytest.raises(BaseException) as raised:  # noqa: B017 - OSError, or a group of it
        await app(scope, receive, send)
    assert "client went away" in repr(raised.value) or isinstance(raised.value, OSError)
    text = registry.render()
    assert ('omnia_infer_stream_seconds_count{model="",mode="",outcome="disconnected"} 1.0'
            in text)
    assert (b"x-request-id", sent[0]["headers"][-1][1]) in sent[0]["headers"]


class TestTheAccessLine:
    def test_it_carries_the_request_id_and_the_fields(self, gateway, caplog):
        client, _container = gateway
        with caplog.at_level(logging.INFO, logger="omnia_infer.access"):
            client.get("/v1/models", headers={"X-Request-Id": "live-090-check"})
        [record] = [r for r in caplog.records if r.name == "omnia_infer.access"]
        assert record.request_id == "live-090-check"
        assert (record.method, record.route, record.status) == ("GET", "/v1/models", 401)
        assert record.levelno == logging.INFO and record.client == "testclient"
        from omnia_infer.core.telemetry import JsonLineFormatter

        line = json.loads(JsonLineFormatter().format(record))
        assert line["request_id"] == "live-090-check" and line["status"] == 401

    def test_health_is_logged_at_debug(self, gateway, caplog):
        client, _container = gateway
        with caplog.at_level(logging.DEBUG, logger="omnia_infer.access"):
            client.get("/health")
        [record] = [r for r in caplog.records if r.name == "omnia_infer.access"]
        assert record.levelno == logging.DEBUG and record.route == "/health"


async def test_a_client_gone_before_a_clean_end_is_still_disconnected():
    """A middleware between (Starlette's ``BaseHTTPMiddleware``, the access guard's) may close
    a reply cleanly after its client went away: the ``http.disconnect`` it read says so."""
    registry = MetricRegistry()

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")]})
        await send({"type": "http.response.body", "body": b"data: one\n\n", "more_body": True})
        assert (await receive())["type"] == "http.disconnect"
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    middleware = TelemetryMiddleware(app, metrics=GatewayMetrics(registry, "t"),
                                     routes=RouteLabel(FastAPI()), clock=FakeClock())

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [],
             "query_string": b"", "client": ("127.0.0.1", 5000)}
    await middleware(scope, receive, send)
    assert ('omnia_infer_stream_seconds_count{model="",mode="",outcome="disconnected"} 1.0'
            in registry.render())


async def test_a_method_outside_the_known_ones_is_other():
    """h11 passes any token through as the method: a label never holds one verbatim."""
    registry = MetricRegistry()
    app = _tiny(GatewayMetrics(registry, "t"))

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        pass

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": "AAAA0001", "scheme": "http", "path": "/plain", "raw_path": b"/plain",
             "query_string": b"", "root_path": "", "headers": [],
             "client": ("127.0.0.1", 5000), "server": ("127.0.0.1", 8721)}
    await app(scope, receive, send)
    text = registry.render()
    assert 'method="other"' in text and "AAAA0001" not in text


def test_a_refused_scrape_is_logged_at_info(gateway, caplog):
    client, _container = gateway
    with caplog.at_level(logging.INFO, logger="omnia_infer.access"):
        assert client.get("/metrics").status_code == 401
    [record] = [r for r in caplog.records if r.name == "omnia_infer.access"]
    assert record.levelno == logging.INFO and record.route == "/metrics"


class TestAnExceptionNoHandlerTakes:
    """Answered here, 500 ``internal_error`` with the request's id, and logged with its
    traceback under that id."""

    def test_it_is_a_500_carrying_the_id(self, caplog):
        registry = MetricRegistry()
        with caplog.at_level(logging.ERROR, logger="omnia_infer.server.api.telemetry"), \
                TestClient(_tiny(GatewayMetrics(registry, "t"))) as client:
            response = client.get("/broken", headers={"X-Request-Id": "bug-500"})
        assert response.status_code == 500
        assert response.headers["x-request-id"] == "bug-500"
        assert response.json()["error"]["code"] == "internal_error"
        assert "bug-500" in response.json()["error"]["message"]
        [record] = [r for r in caplog.records if r.name == "omnia_infer.server.api.telemetry"]
        assert record.exc_info is not None and "a bug" in str(record.exc_info[1])
        assert 'route="/broken",method="GET",status="500"' in registry.render()

    def test_through_the_whole_app_too(self, gateway, monkeypatch):
        """The access guard (a ``BaseHTTPMiddleware``) sits between: the exception still
        reaches this middleware, not Starlette's id-less 500."""
        client, container = gateway

        def broken(**_kwargs):
            raise RuntimeError("a bug")

        monkeypatch.setattr(container.control_service, "status", broken)
        token = container.tokens.issue("t")
        response = client.get("/admin/status", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 500
        assert response.json()["error"]["code"] == "internal_error"
        assert HEX_ID.fullmatch(response.headers["x-request-id"])

    async def test_once_the_answer_started_it_is_re_raised(self):
        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            raise RuntimeError("mid-reply")

        middleware = TelemetryMiddleware(app, metrics=GatewayMetrics(MetricRegistry(), "t"),
                                         routes=RouteLabel(FastAPI()), clock=FakeClock())
        sent = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "GET", "path": "/x", "headers": [],
                 "query_string": b"", "client": ("127.0.0.1", 5000)}
        with pytest.raises(RuntimeError, match="mid-reply"):
            await middleware(scope, receive, send)
        assert [m["type"] for m in sent] == ["http.response.start"]


async def test_a_health_poll_left_with_no_answer_stays_quiet(caplog):
    """A client gone before ``/health`` was answered is not a refusal: no INFO line."""

    async def app(scope, receive, send):
        assert (await receive())["type"] == "http.disconnect"

    routed = FastAPI()
    routed.get("/health")(lambda: {})
    middleware = TelemetryMiddleware(app, metrics=GatewayMetrics(MetricRegistry(), "t"),
                                     routes=RouteLabel(routed), clock=FakeClock())

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    scope = {"type": "http", "method": "GET", "path": "/health", "headers": [],
             "query_string": b"", "client": ("127.0.0.1", 5000)}
    with caplog.at_level(logging.DEBUG, logger="omnia_infer.access"):
        await middleware(scope, receive, send)
    [record] = [r for r in caplog.records if r.name == "omnia_infer.access"]
    assert record.levelno == logging.DEBUG and (record.route, record.status) == ("/health", 500)


class TestTheTenant:
    """Under tenancy the access line names the token's tenant and the request is recorded per
    tenant; without it the line is exactly as before."""

    def _line(self, tmp_path, caplog, config: str, **issue):
        (tmp_path / "config.toml").write_text(config, encoding="utf-8")
        container = Container(tmp_path)
        token = container.tokens.issue("app", **issue)
        with TestClient(ApiApp(container).build()) as client, \
                caplog.at_level(logging.INFO, logger="omnia_infer.access"):
            assert client.get("/v1/models",
                              headers={"Authorization": f"Bearer {token}"}).status_code == 200
        [record] = [r for r in caplog.records if r.name == "omnia_infer.access"]
        return record, container

    def test_without_tenancy_the_line_has_no_tenant(self, tmp_path, caplog):
        record, container = self._line(tmp_path, caplog, "", tenant="team-a")
        assert not hasattr(record, "tenant") and " for " not in record.getMessage()
        assert "omnia_infer_tenant_" not in container.metrics.render()

    def test_under_tenancy_it_names_the_tenant(self, tmp_path, caplog):
        record, container = self._line(tmp_path, caplog, "[tenants]\n", tenant="team-a")
        assert record.tenant == "team-a"
        assert record.getMessage().startswith("GET /v1/models 200 ")
        assert " for team-a from testclient" in record.getMessage()
        assert ('omnia_infer_tenant_request_seconds_count{tenant="team-a"}'
                in container.metrics.render())
