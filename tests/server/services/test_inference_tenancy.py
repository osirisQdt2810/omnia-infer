"""§7's exit criterion for 0.16, on fake engines: one noisy tenant cannot push another's p99
TTFT past its SLO (D23). One replica of two slots on an ``omnia-infer fake-engine`` process
(about 100 ms a request); a ``noisy`` tenant runs 40 closed-loop clients (whole replies: the
fake engine runs any number at once, so the pool's two slots stand for the engine's own
limit), a ``quiet`` one 30 streamed requests in a row (each holding its slot to its end).
With ``[tenants]`` quiet is never refused and at most 4 noisy replies finish while any quiet
request waits for its first chunk (an order, not a wall-clock time: a busy runner once pushed a
p99 bound over); with tenancy off (the control) it is refused or waits behind 8 or more (so
the test is not vacuous); noisy is still served meanwhile; and the fair room ends with every slot
back (none lost to a stream). That no slot idles while a request waits is the fair rooms'
property test (``replicas/test_fairness_properties.py``), not a throughput measured here, which
depends on the runner's timers."""

from __future__ import annotations

import asyncio
import json
import socket
import sys

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.home.tenants import TenancySettings, TenantPolicy
from omnia_infer.core.telemetry import MetricRegistry, RequestContext
from omnia_infer.devices.probes.cpu import CpuProbe
from omnia_infer.inference.serving.ledger import QuotaLedger
from omnia_infer.inference.serving.metrics import ServingMetrics
from omnia_infer.inference.serving.model_manager import ModelManager
from omnia_infer.inference.serving.quota.gate import QuotaGate
from omnia_infer.inference.serving.replicas.pool import WorkerPool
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


def _service(port: int, logs, *, tenancy: bool) -> tuple[InferenceService, WorkerPool]:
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
    return InferenceService(manager, ModelResolver(installed), GatewayMetrics(registry, "t"),
                            quota=gate), pool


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

    async def quiet() -> tuple[list[int], int]:
        # How many noisy replies finished while each quiet request waited for its first chunk:
        # an order, not a time, so a slow or busy runner cannot change it.
        overtaken, refused = [], 0
        stream = json.dumps({"model": "fake", "stream": True,
                             "messages": [{"role": "user", "content": "q"}]}).encode()
        for _ in range(QUIET_REQUESTS):
            began = noisy_done
            try:
                forwarded = await _as("quiet", lambda: service.call(
                    "text", UpstreamCall("POST", CHAT, stream, streaming=True)))
            except QueueFullFailure:
                refused += 1
                await asyncio.sleep(SERVICE_SECONDS)
                continue
            first = None
            async for _chunk in StreamRelay.chunks(forwarded):
                first = noisy_done if first is None else first
            overtaken.append(first - began)
        return overtaken, refused

    clients = [asyncio.create_task(noisy()) for _ in range(NOISY_CLIENTS)]
    await asyncio.sleep(0.5)  # the room fills first
    before = noisy_done
    overtaken, refused = await quiet()
    done = noisy_done - before
    stop.set()
    await asyncio.gather(*clients)
    return {"overtaken": max(overtaken, default=None), "served": len(overtaken),
            "refused": refused, "noisy_done": done}


@pytest.mark.timeout(120)
async def test_a_noisy_tenant_cannot_push_a_quiet_one_past_its_slo(engine, tmp_path):
    service, pool = _service(engine, tmp_path, tenancy=True)
    fair = await _run(service)
    control = await _run(_service(engine, tmp_path, tenancy=False)[0])
    # Fair: never refused, and served within the slots' next turns (2 slots: at most a few noisy
    # replies finish first). Without fairness it waits behind the 16-deep room, or is refused.
    assert fair["refused"] == 0 and fair["served"] == QUIET_REQUESTS, fair
    assert fair["overtaken"] <= 4, fair
    assert fair["noisy_done"] > 0, fair
    assert control["refused"] > 0 or control["overtaken"] >= 8, control
    [queue] = pool._queues
    assert (queue.in_flight, queue.waiting, queue._streams, queue._free) == (0, 0, 0, 2)
