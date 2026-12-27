"""The gateway's overhead rig (architecture §6.13): ``python -m tests.fakes.overhead``.

It serves the gateway's ``/v1`` surface (the chat router, the inference service and the
telemetry middleware, over a uvicorn socket) with one model whose replicas are ``omnia-infer
fake-engine`` processes, then runs ``omnia-infer bench --baseline-url`` as a subprocess: the
same plan straight to an engine, then through the gateway. It prints one JSON line: what the
gateway adds (bench's ``overhead`` line, both summaries) and the gateway's CPU seconds per
1000 requests (this process's ``time.process_time()`` over the gateway's run alone; bench is
another process). With ``--replicas`` above 1 the pool has a routing profile, so every request
is routed. The same file runs on 0.14 (its pools take a router) and on 0.15 (a profile), so
the two can be compared on one machine. With ``--tenants N`` (0.16) tenancy is on: requests are
spread over N tenants, round robin, each admitted through the in-process quota gate into fair
waiting rooms. With ``--kv`` (0.17) the fake engines keep a prefix cache that publishes vLLM's
KV events, relayed in process into the router's index, so every request with a full chunk of
prompt (``--prompt-chars``) is tokenised by an engine first: the line adds that call's p50 and
p99, and the rate at which KV events are keyed and applied to an index. With ``--kv-local``
(0.19, D31) the gateway tokenises the prompts itself, in its tokenizer lanes, with the files in
``--tokenizer-dir`` (else a synthetic byte-level tokenizer built for the run), and the engines
tokenise with the same files: the line adds each lane round trip's p50 and p99, for a prompt
found in the lane's PrefixStore (``hit``) and for one encoded (``miss``), and the lanes'
answers by status. ``--bench-args`` passes more arguments to bench (its shared-prefix workload).
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import shlex
import socket
import sys
import tempfile
import time
from pathlib import Path


class _RunningGroup:
    def poll(self):
        return None


class _Tenants:
    """Each request for the next of ``count`` tenants, as ``AccessGuard`` would label it."""

    def __init__(self, app, count: int) -> None:
        self.app = app
        self.count = count
        self.next = 0

    async def __call__(self, scope, receive, send):
        from omnia_infer.core.telemetry import RequestContext

        context = RequestContext.current()
        if scope["type"] == "http" and context is not None:
            context.assign(f"tenant-{self.next % self.count}")
            self.next += 1
        await self.app(scope, receive, send)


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


def _pool(model: str, replicas: int, concurrency: int, logs: Path, tenants: int = 0):
    from omnia_infer.core.home.tables import RoutingSettings
    from omnia_infer.inference.serving.replicas.pool import WorkerPool

    kwargs = {"fair_queues": True} if tenants else {}
    if replicas > 1:
        try:  # 0.15: a profile
            WorkerPool(model, 0, logs, launch_factory=None, routing=RoutingSettings())
            kwargs["routing"] = RoutingSettings()
        except TypeError:  # 0.14: a router
            from omnia_infer.inference.serving.routing import Router

            kwargs["router"] = Router.from_settings(RoutingSettings(), model=model)
    return WorkerPool(model, 0, logs, launch_factory=lambda port, device, offload: None,
                      max_replicas=replicas, max_concurrency=concurrency, **kwargs)


async def _wait_for(port: int) -> None:
    for _ in range(200):
        try:
            _reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.close()
            return
        except OSError:
            await asyncio.sleep(0.05)
    raise RuntimeError(f"nothing listens on {port}")


async def run(args: argparse.Namespace) -> dict:
    from fastapi import FastAPI

    from omnia_infer.client.schemas.values import Mode, ModelRef
    from omnia_infer.core.telemetry import MetricRegistry
    from omnia_infer.devices.probes.cpu import CpuProbe
    from omnia_infer.inference.serving.metrics import ServingMetrics
    from omnia_infer.inference.serving.model_manager import ModelManager
    from omnia_infer.inference.serving.replicas.request_queue import RequestQueue
    from omnia_infer.inference.serving.replicas.worker import Worker
    from omnia_infer.server.api.routes.openai.chat import ChatRouter
    from omnia_infer.server.api.telemetry import RouteLabel, TelemetryMiddleware
    from omnia_infer.server.bootstrap.listener import SideListener
    from omnia_infer.server.services.inference import InferenceService, ModelResolver
    from omnia_infer.server.services.metrics import GatewayMetrics

    model = "fake"
    ports = [_free_port() for _ in range(args.replicas)]
    kv_ports = [_free_port() for _ in ports] if args.kv else []
    local = _tokenizer_dir(args) if args.kv_local else ""
    kv_flags = [("--kv-blocks", "100000", "--kv-events", f"tcp://127.0.0.1:{p}",
                 *(("--tokenizer", local) if local else ())) for p in kv_ports] \
        or [()] * len(ports)
    engines = [await asyncio.create_subprocess_exec(
        sys.executable, "-m", "omnia_infer", "fake-engine", "--port", str(port), "--model",
        model, "--tokens", str(args.max_tokens), *flags, stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL) for port, flags in zip(ports, kv_flags, strict=True)]
    tokenize: list[float] = []
    lanes, laned = None, collections.defaultdict(list)
    listener = None
    try:
        for port in ports:
            await _wait_for(port)
        logs = Path(tempfile.mkdtemp(prefix="overhead-"))
        registry = MetricRegistry()
        manager = ModelManager({"cpu": CpuProbe()}, metrics=ServingMetrics(registry))
        pool = _pool(model, args.replicas, args.concurrency, logs, args.tenants)
        for port in ports:
            if args.tenants:  # 0.16: the pool wires its own replica (a stream frees its slot)
                worker, _queue = pool._new_replica()
                worker.port = port
            else:
                worker = Worker(model, lambda port, device, offload: None, port, logs)
                pool._workers.append(worker)
                pool._queues.append(RequestQueue(max_concurrency=args.concurrency))
            worker._group = _RunningGroup()
        ref = ModelRef(model, Mode.CPU)
        manager.register(ref, "text", pool, "cpu", "fake-engine")
        if args.kv:
            _kv(pool, kv_ports, tokenize)
            manager.start_kv()
        if local:
            lanes = _local(pool, model, local, laned)
        installed, gateway = _OneModel(ref), GatewayMetrics(registry, "overhead")
        tenancy, telemetry = {}, {}
        if args.tenants:
            from omnia_infer.core.home.tenants import TenancySettings, TenantPolicy
            from omnia_infer.inference.serving.ledger import QuotaLedger
            from omnia_infer.inference.serving.quota.gate import QuotaGate
            from omnia_infer.server.services.tenancy.metrics import TenantMetrics

            gate = QuotaGate(QuotaLedger(TenancySettings(TenantPolicy())))
            tenancy = {"quota": gate, "tenant_metrics": TenantMetrics(registry, gate)}
            telemetry = {"tenants": tenancy["tenant_metrics"]}
        app = FastAPI()
        app.include_router(ChatRouter(_inference(InferenceService, manager,
                                                 ModelResolver(installed), installed, gateway,
                                                 tenancy)).router())
        if args.tenants:
            app.add_middleware(_Tenants, count=args.tenants)
        app.add_middleware(TelemetryMiddleware, metrics=gateway, routes=RouteLabel(app),
                           **telemetry)
        listener = SideListener(app, host="127.0.0.1", port=0)
        url = f"http://127.0.0.1:{await listener.start()}"
        bench = [args.bench_python, "-m", "omnia_infer", "bench", "--model", model, "--quiet",
                 "--requests", str(args.requests), "--concurrency", str(args.concurrency),
                 "--max-tokens", str(args.max_tokens), "--warmup", "8"]
        bench += shlex.split(args.bench_args)
        if args.prompt_chars:
            bench += ["--prompt", ("A lighthouse keeper finds a message in a bottle. "
                                   * (args.prompt_chars // 50 + 1))[:args.prompt_chars]]
        process = await asyncio.create_subprocess_exec(
            *bench, "--url", url, "--baseline-url", f"http://127.0.0.1:{ports[0]}",
            stdout=asyncio.subprocess.PIPE)
        cpu = {}
        lines = []
        while True:
            raw = await process.stdout.readline()
            if not raw:
                break
            line = json.loads(raw)
            lines.append(line)
            if line["event"] == "bench_start":
                cpu[line["url"]] = time.process_time()
            elif line["event"] == "summary" and len(cpu) == 2:
                cpu["gateway"] = time.process_time() - cpu[url]
        await process.wait()
        summaries = [line for line in lines if line["event"] == "summary"]
        overhead = next((line for line in lines if line["event"] == "overhead"), None)
        import omnia_infer

        extra = {}
        if args.kv:
            ordered = sorted(tokenize)
            extra = {"kv": True, "prompt_chars": args.prompt_chars, "tokenized": len(ordered),
                     "tokenize_ms_p50": round(ordered[len(ordered) // 2] * 1000, 3)
                     if ordered else None,
                     "tokenize_ms_p99": round(ordered[int(len(ordered) * 0.99)] * 1000, 3)
                     if ordered else None,
                     "kv_ingest_blocks_per_s": _ingest_rate()}
        if local:
            extra["local"] = _lane_summary(laned)
        return {**extra, "version": omnia_infer.__version__, "replicas": args.replicas,
                "tenants": args.tenants,
                "requests": args.requests, "concurrency": args.concurrency,
                "overhead": overhead, "baseline_ttft_ms": summaries[0]["ttft_ms"],
                "gateway_ttft_ms": summaries[1]["ttft_ms"],
                "gateway_cpu_s_per_1k": round(cpu["gateway"] * 1000
                                              / summaries[1]["requests"]["completed"], 3)}
    finally:
        if listener is not None:
            await listener.stop()
        if lanes is not None:
            await lanes.aclose()
        for engine in engines:
            engine.terminate()
            await engine.wait()


def _inference(service, manager, resolver, installed, gateway, tenancy: dict):
    """The inference service, built as this version's takes it: 0.18 resolves and ensures
    through its resolver alone; up to 0.17 it took the installed models too."""
    try:
        return service(manager, resolver, gateway, **tenancy)
    except TypeError:
        return service(manager, resolver, installed, gateway, **tenancy)


def _kv(pool, kv_ports: list[int], tokenize: list[float]) -> None:
    """0.17: each replica's launch says where its engine publishes KV events and tokenises;
    every tokenize call of the pool is timed into ``tokenize``."""
    from omnia_infer.devices import Device
    from omnia_infer.inference.engines.kv.source import EngineKvEvents
    from omnia_infer.inference.engines.launch import WorkerLaunch
    from omnia_infer.inference.serving.prompts.engine import EngineTokenizer

    for index, (worker, port) in enumerate(zip(pool.workers, kv_ports, strict=True)):
        worker.launch_spec = WorkerLaunch(("fake-engine",), kv_events=EngineKvEvents(
            f"tcp://127.0.0.1:{port}", "vllm", "", "/tokenize"))
        worker._device = Device(backend="cpu", index=index, name="cpu", memory_total_mib=0)
    asked = EngineTokenizer._ask

    async def timed(self, *args):
        began = time.perf_counter()
        try:
            return await asked(self, *args)
        finally:
            tokenize.append(time.perf_counter() - began)

    EngineTokenizer._ask = timed


def _tokenizer_dir(args: argparse.Namespace) -> str:
    """``--tokenizer-dir``, else a synthetic byte-level tokenizer built for this run."""
    if args.tokenizer_dir:
        return args.tokenizer_dir
    from tests.fakes.tokenizer_files import build

    return str(build("byte_level", Path(tempfile.mkdtemp(prefix="overhead-tok-")) / "t"))


def _local(pool, model: str, directory: str, laned: dict):
    """0.19: ``pool``'s prompts keyed in this process's tokenizer lanes, each lane round trip
    timed into ``laned[status]`` (``ok`` split into ``hit`` and ``miss``)."""
    from omnia_infer.inference.serving.prompts import (
        EngineTokenizer,
        PromptKeyer,
        TokenizerFiles,
        TokenizerPool,
    )

    files = TokenizerFiles.of(Path(directory))
    lanes = TokenizerPool()
    submit = lanes.submit

    async def timed(job, lane_key):
        began = time.perf_counter()
        result = await submit(job, lane_key)
        status = ("hit" if result.cached_tokens else "miss") if result.status == "ok" \
            else result.status
        laned[status].append(time.perf_counter() - began)
        return result

    lanes.submit = timed
    pool.prompts = PromptKeyer(model, files, lanes, EngineTokenizer())
    return lanes


def _lane_summary(laned: dict) -> dict:
    out = {}
    for status, seconds in sorted(laned.items()):
        ordered = sorted(seconds)
        out[status] = {"count": len(ordered),
                       "ms_p50": round(ordered[len(ordered) // 2] * 1000, 3),
                       "ms_p99": round(ordered[int(len(ordered) * 0.99)] * 1000, 3)}
    return out


def _ingest_rate(blocks: int = 50_000) -> float:
    """KV events keyed by the agent and applied to a router's index, in blocks a second: one
    run's stored blocks in batches of 64, then removed (§6.13's trigger: 50 000 a second)."""
    import hashlib

    from omnia_infer.inference.agents.kv_relay import KvKeyer
    from omnia_infer.inference.engines.kv.batches import StoredBlocks
    from omnia_infer.inference.engines.kv.keys import BlockKeys
    from omnia_infer.inference.serving.routing import KvBlockIndex

    keyer, index = KvKeyer("m"), KvBlockIndex()
    index.reset("r/1", 16)
    hashes = [hashlib.sha256(str(i).encode()).digest() for i in range(blocks)]
    began = time.perf_counter()
    for start in range(0, blocks, 64):
        part = tuple(hashes[start:start + 64])
        events, _dropped, _size = keyer.key([StoredBlocks(
            part, hashes[start - 1] if start else None, tuple(range(16 * len(part))), 16)])
        for event in events:
            index.stored("r/1", [BlockKeys.parse(k) for k in event.stored.keys], 1, 16)
    return round(blocks / (time.perf_counter() - began))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="overhead")
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--tenants", type=int, default=0,
                        help="0.16: tenancy on, requests spread over this many tenants")
    parser.add_argument("--kv", action="store_true",
                        help="0.17: KV events and engine tokenising (needs --replicas 2+)")
    parser.add_argument("--kv-local", action="store_true",
                        help="0.19: KV events, the prompts tokenised in the gateway's lanes")
    parser.add_argument("--tokenizer-dir", default="",
                        help="the tokenizer files for --kv-local (else a synthetic one)")
    parser.add_argument("--bench-args", default="", help="more arguments for bench")
    parser.add_argument("--prompt-chars", type=int, default=0,
                        help="send a prompt of this many characters (0: bench's own)")
    parser.add_argument("--bench-python", default=sys.executable,
                        help="the interpreter whose omnia-infer runs bench (one with "
                             "--baseline-url, so 0.14's gateway is measured by the same bench)")
    args = parser.parse_args(argv)
    args.kv = args.kv or args.kv_local
    print(json.dumps(asyncio.run(run(args)), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
