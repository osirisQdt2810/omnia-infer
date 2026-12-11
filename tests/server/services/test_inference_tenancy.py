"""§7's exit criterion for 0.16, on fake engines: one noisy tenant cannot push another's p99
TTFT past its SLO (D23). One replica of two slots on an ``omnia-infer fake-engine`` process
(about 100 ms a request); a ``noisy`` tenant runs 40 closed-loop clients (whole replies: the
fake engine runs any number at once, so the pool's two slots stand for the engine's own
limit), a ``quiet`` one 30 streamed requests in a row (each holding its slot to its end).
With ``[tenants]`` quiet is never refused and its p99 TTFT stays within 3 service times; with
tenancy off (the control) it is refused or waits more than 5 (so
the test is not vacuous); and fairness is work-conserving: what both tenants complete together
is at least nine tenths of what the control completes (quiet's fair share comes out of noisy's,
never out of the replica's)."""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import time

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.home.tenants import TenancySettings, TenantPolicy
from omnia_infer.core.telemetry import MetricRegistry, RequestContext
from omnia_infer.devices.probes.cpu import CpuProbe
from omnia_infer.inference.serving import ModelManager, ServingMetrics, WorkerPool
from omnia_infer.inference.serving.ledger import QuotaLedger
from omnia_infer.inference.serving.quota import QuotaGate
from omnia_infer.server.api.routes.openai.stream_relay import StreamRelay
from omnia_infer.server.services.failures import QueueFullFailure
from omnia_infer.server.services.inference import InferenceService, ModelResolver, UpstreamCall
from omnia_infer.server.services.metrics import GatewayMetrics

SERVICE_SECONDS = 0.1
TOKENS = 10
NOISY_CLIENTS = 40
QUIET_REQUESTS = 30
CHAT = "/v1/chat/completions"


class _Running:
    def poll(self):
        return None


class _OneModel:
    def __init__(self, ref) -> None:
        self.ref = ref

    def resolve(self, kind, model_id, mode=None):
        return self.ref

    def ensure(self, ref) -> None:
        pass


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
async def engine(tmp_path):
    port = _free_port()
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "omnia_infer", "fake-engine", "--port", str(port), "--tokens",
        str(TOKENS), "--tokens-per-s", str(TOKENS / SERVICE_SECONDS),
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    for _ in range(200):
        try:
            _reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.close()
            break
        except OSError:
            await asyncio.sleep(0.05)
    yield port
    process.terminate()
    await process.wait()


def _service(port: int, logs, *, tenancy: bool) -> InferenceService:
    registry = MetricRegistry()
    manager = ModelManager({"cpu": CpuProbe()}, metrics=ServingMetrics(registry))
    pool = WorkerPool("fake", 0, logs, launch_factory=lambda port, device, offload: None,
                      max_concurrency=2, fair_queues=tenancy)
    worker, _queue = pool._new_replica()
    worker.port = port
    worker._group = _Running()
    ref = ModelRef("fake", Mode.CPU)
    manager.register(ref, "text", pool, "cpu", "fake-engine")
    gate = QuotaGate(QuotaLedger(TenancySettings(TenantPolicy()))) if tenancy else None
    installed = _OneModel(ref)
    return InferenceService(manager, ModelResolver(installed), installed,
                            GatewayMetrics(registry, "t"), quota=gate)


async def _as(tenant: str, call):
    context, token = RequestContext.begin(None)
    context.assign(tenant)
    try:
        return await call()
    finally:
        RequestContext.end(token)


async def _run(service: InferenceService) -> dict:
    stop = asyncio.Event()
    noisy_done = 0
    body = json.dumps({"model": "fake", "messages": [{"role": "user", "content": "x"}]})

    async def noisy() -> None:
        nonlocal noisy_done
        while not stop.is_set():
            try:
                await _as("noisy", lambda: service.call(
                    "text", UpstreamCall("POST", CHAT, body.encode())))
                noisy_done += 1
            except QueueFullFailure:
                await asyncio.sleep(0.05)  # a refused client waits a little, then asks again

    async def quiet() -> tuple[list[float], int]:
        ttfts, refused = [], 0
        stream = json.dumps({"model": "fake", "stream": True,
                             "messages": [{"role": "user", "content": "q"}]}).encode()
        for _ in range(QUIET_REQUESTS):
            began = time.monotonic()
            try:
                forwarded = await _as("quiet", lambda: service.call(
                    "text", UpstreamCall("POST", CHAT, stream, streaming=True)))
            except QueueFullFailure:
                refused += 1
                await asyncio.sleep(SERVICE_SECONDS)
                continue
            first = None
            async for _chunk in StreamRelay.chunks(forwarded):
                first = first or time.monotonic()
            ttfts.append(first - began)
        return ttfts, refused

    clients = [asyncio.create_task(noisy()) for _ in range(NOISY_CLIENTS)]
    await asyncio.sleep(0.5)  # the room fills first
    began, before = time.monotonic(), noisy_done
    ttfts, refused = await quiet()
    seconds, done = time.monotonic() - began, noisy_done - before
    stop.set()
    await asyncio.gather(*clients)
    ttfts.sort()
    return {"p99": ttfts[min(len(ttfts) - 1, int(0.99 * len(ttfts)))] if ttfts else None,
            "refused": refused, "noisy_per_s": done / seconds,
            "both_per_s": (done + len(ttfts)) / seconds}


@pytest.mark.timeout(120)
async def test_a_noisy_tenant_cannot_push_a_quiet_one_past_its_slo(engine, tmp_path):
    fair = await _run(_service(engine, tmp_path, tenancy=True))
    control = await _run(_service(engine, tmp_path, tenancy=False))
    assert fair["refused"] == 0, fair
    assert fair["p99"] <= 3 * SERVICE_SECONDS, fair
    assert control["refused"] > 0 or control["p99"] > 5 * SERVICE_SECONDS, control
    assert fair["both_per_s"] >= 0.9 * control["both_per_s"], (fair, control)
