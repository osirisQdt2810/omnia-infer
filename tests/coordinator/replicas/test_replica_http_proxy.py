"""A real HTTP request through the gateway proxy to a real worker process — the bug every mock
missed: ``Worker.send()`` forwarded the inbound ``Content-Length``, ``Host`` and ``Connection``
headers verbatim, so a body ``Worker._rewritten()`` grew (adding ``"model"``) reached the real
worker under a now-stale, too-small ``Content-Length`` — exactly what broke every ``/v1/*`` call
on a real deployment.

The worker here is a REAL stdlib ``http.server`` in a background thread (a real socket, a real
``httpx`` client, no mocks of either), reached through the actual FastAPI routers
(``ChatRouter``, ``SpeechRouter``) a real request hits — ``ModelManager.forward`` ->
``WorkerPool.forward`` -> ``Worker.send()``, unchanged.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.model_manager import ModelManager
from omnia_infer.coordinator.replicas.pool import WorkerPool
from omnia_infer.coordinator.replicas.replica import Worker
from omnia_infer.coordinator.replicas.request_queue import RequestQueue
from omnia_infer.core.devices.probes.cpu.probe import CpuProbe
from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.gateway.api.openai.audio.speech import SpeechRouter
from omnia_infer.gateway.api.openai.audio.transcription import TranscriptionRouter
from omnia_infer.gateway.api.openai.language.chat import ChatRouter
from omnia_infer.gateway.metrics import GatewayMetrics
from omnia_infer.gateway.pipeline.inference import InferenceService, ModelResolver
from tests.fakes.managers import local_manager


class _RecordingHandler(BaseHTTPRequestHandler):
    """Stands in for an engine's own worker process: echoes back exactly what it received, so
    the test can assert on what THE GATEWAY actually put on the wire — not what it meant to."""

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        payload = json.dumps({"headers": dict(self.headers), "body": body.decode("utf-8")}
                             ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args: object) -> None:
        return  # silent: this is a test fixture, not a real worker's own log


class _RunningGroup:
    """Stands in for a real process tree: already running, never exits on its own."""

    def poll(self):
        return None


class _OneModel:
    """``InstalledModels`` resolving every request to the one model registered here."""

    def __init__(self, ref: ModelRef) -> None:
        self.ref = ref

    def resolve(self, kind, model_id, mode=None) -> ModelRef:
        return self.ref

    def ensure(self, ref) -> None:
        pass


def _register_a_real_worker(model_manager: ModelManager, model_id: str, kind: str,
                            worker_port: int, tmp_path) -> ModelRef:
    pool = WorkerPool(model_id, 0, tmp_path, launch_factory=lambda port, device, offload: None)
    worker = Worker(model_id, lambda port, device, offload: None, worker_port, tmp_path)
    worker._group = _RunningGroup()  # "already running": send() never has to start it
    pool._workers.append(worker)
    pool._queues.append(RequestQueue())
    ref = ModelRef(model_id, Mode.CPU)
    model_manager.register(ref, kind, pool, "cpu", "echo")
    return ref


def _app(model_manager: ModelManager, ref: ModelRef) -> FastAPI:
    installed = _OneModel(ref)
    inference = InferenceService(model_manager, ModelResolver(installed),
                                 GatewayMetrics(MetricRegistry(), "test"))
    app = FastAPI()
    app.include_router(ChatRouter(inference).router())
    app.include_router(TranscriptionRouter(inference).router())
    app.include_router(SpeechRouter(inference).router())
    return app


def test_chat_completions_strips_hop_by_hop_headers_and_forwards_the_rewritten_body_whole(
        tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RecordingHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        model_manager = local_manager({"cpu": CpuProbe()})
        ref = _register_a_real_worker(model_manager, "echo-model", "text",
                                      server.server_address[1], tmp_path)
        app = _app(model_manager, ref)
        # "model" must match the registered id exactly (routing), so Worker._rewritten()'s own
        # overwrite is a same-value no-op; a non-ASCII character still forces the rewritten
        # body to GROW (json.dumps() escapes it to "\\uXXXX", httpx's own encoder does not) —
        # past what TestClient's Content-Length (computed for the body as SENT) declared,
        # exactly the mismatch that crashed a real worker on a stale, forwarded header.
        body = {"model": "echo-model", "messages": [{"role": "user", "content": "xin chào"}]}
        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions", json=body,
                headers={"Connection": "close", "Host": "evil.example", "X-Extra": "kept",
                         "X-Omnia-Mode": "cpu"})

        assert response.status_code == 200
        echoed = response.json()
        headers = {k.lower(): v for k, v in echoed["headers"].items()}

        # the rewritten (longer) body arrived WHOLE, not truncated by a stale Content-Length:
        assert json.loads(echoed["body"]) == body
        # framing headers of the INBOUND request were never replayed onto the worker: httpx's
        # own (the loopback target, "keep-alive") were used instead of the client's own,
        # unrelated ones:
        assert headers["host"] == f"127.0.0.1:{server.server_address[1]}"
        assert headers["connection"] == "keep-alive"
        # an ordinary header is untouched; the gateway's own mode header never reaches it:
        assert headers["x-extra"] == "kept"
        assert "x-omnia-mode" not in headers
    finally:
        server.shutdown()


def test_audio_transcriptions_forwards_a_multipart_body_intact(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RecordingHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        model_manager = local_manager({"cpu": CpuProbe()})
        ref = _register_a_real_worker(model_manager, "echo-model", "stt",
                                      server.server_address[1], tmp_path)
        app = _app(model_manager, ref)
        request = httpx.Request("POST", "http://x/", files={"file": ("a.wav", b"RIFF....WAVE",
                                                                     "audio/wav")})
        content_type, raw_body = request.headers["content-type"], request.read()

        with TestClient(app) as client:
            response = client.post(
                "/v1/audio/transcriptions", content=raw_body,
                headers={"Content-Type": content_type, "Connection": "close",
                        "Host": "evil.example"})

        assert response.status_code == 200
        echoed = response.json()
        headers = {k.lower(): v for k, v in echoed["headers"].items()}
        assert echoed["body"].encode("utf-8") == raw_body
        assert headers["content-length"] == str(len(raw_body))
        assert headers["content-type"] == content_type
        assert headers["host"] == f"127.0.0.1:{server.server_address[1]}"
        assert headers["connection"] == "keep-alive"
    finally:
        server.shutdown()


def test_a_streamed_chat_carries_its_request_id_to_the_engine_and_into_the_metrics(tmp_path):
    """The gateway end to end: the engine receives the request's id, the client gets it back,
    and the scrape shows the request, its stream and its slot wait under the model's labels."""
    from omnia_infer.coordinator.metrics import ServingMetrics
    from omnia_infer.gateway.api.telemetry import RouteLabel, TelemetryMiddleware
    from tests.bootstrap.commands.tools.bench.load.fake_engine import FakeStreamingEngine

    registry = MetricRegistry()
    with FakeStreamingEngine(tokens=4) as engine:
        model_manager = local_manager({"cpu": CpuProbe()}, metrics=ServingMetrics(registry))
        port = int(engine.url.rsplit(":", 1)[1])
        ref = _register_a_real_worker(model_manager, "echo-model", "text", port, tmp_path)
        installed, gateway = _OneModel(ref), GatewayMetrics(registry, "test")
        app = FastAPI()
        app.include_router(ChatRouter(InferenceService(
            model_manager, ModelResolver(installed), gateway)).router())
        app.add_middleware(TelemetryMiddleware, metrics=gateway, routes=RouteLabel(app))
        with TestClient(app) as client:
            response = client.post("/v1/chat/completions",
                                   headers={"X-Request-Id": "e2e-check-1"},
                                   json={"model": "echo-model", "stream": True,
                                         "messages": [{"role": "user", "content": "hi"}]})

    assert response.status_code == 200 and response.text.endswith("data: [DONE]\n\n")
    assert response.headers["x-request-id"] == "e2e-check-1"
    assert engine.received[0]["x-request-id"] == "e2e-check-1"
    text = registry.render()
    assert ('omnia_infer_requests_total{route="/v1/chat/completions",method="POST",'
            'status="200",model="echo-model",mode="cpu"} 1.0') in text
    assert ('omnia_infer_stream_seconds_count{model="echo-model",mode="cpu",'
            'outcome="completed"} 1.0') in text
    assert ('omnia_infer_queue_wait_seconds_count{model="echo-model",mode="cpu",'
            'stage="slot"} 1.0') in text
    assert 'omnia_infer_requests_in_flight{model="echo-model",mode="cpu"} 0.0' in text
