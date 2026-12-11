"""The gateway's overhead rig (architecture §6.13): ``python -m tests.fakes.overhead``.

It serves the gateway's ``/v1`` surface (the chat router, the inference service and the
telemetry middleware, over a uvicorn socket) with one model whose replicas are ``omnia-infer
fake-engine`` processes, then runs ``omnia-infer bench --baseline-url`` as a subprocess: the
same plan straight to an engine, then through the gateway. It prints one JSON line: what the
gateway adds (bench's ``overhead`` line, both summaries) and the gateway's CPU seconds per
1000 requests (this process's ``time.process_time()`` over the gateway's run alone; bench is
another process). With ``--replicas`` above 1 the pool has a routing profile, so every request
is routed. The same file runs on 0.14 (its pools take a router) and on 0.15 (a profile), so
the two can be compared on one machine.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import sys
import tempfile
import time
from pathlib import Path


class _RunningGroup:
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


def _pool(model: str, replicas: int, concurrency: int, logs: Path):
    from omnia_infer.core.home.tables import RoutingSettings
    from omnia_infer.inference.serving import WorkerPool

    kwargs = {}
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
    from omnia_infer.inference.serving import ModelManager, RequestQueue, ServingMetrics, Worker
    from omnia_infer.server.api.routes.openai.chat import ChatRouter
    from omnia_infer.server.api.telemetry import RouteLabel, TelemetryMiddleware
    from omnia_infer.server.bootstrap.listener import SideListener
    from omnia_infer.server.services.inference import InferenceService, ModelResolver
    from omnia_infer.server.services.metrics import GatewayMetrics

    model = "fake"
    ports = [_free_port() for _ in range(args.replicas)]
    engines = [await asyncio.create_subprocess_exec(
        sys.executable, "-m", "omnia_infer", "fake-engine", "--port", str(port), "--model",
        model, "--tokens", str(args.max_tokens), stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL) for port in ports]
    listener = None
    try:
        for port in ports:
            await _wait_for(port)
        logs = Path(tempfile.mkdtemp(prefix="overhead-"))
        registry = MetricRegistry()
        manager = ModelManager({"cpu": CpuProbe()}, metrics=ServingMetrics(registry))
        pool = _pool(model, args.replicas, args.concurrency, logs)
        for port in ports:
            worker = Worker(model, lambda port, device, offload: None, port, logs)
            worker._group = _RunningGroup()
            pool._workers.append(worker)
            pool._queues.append(RequestQueue(max_concurrency=args.concurrency))
        ref = ModelRef(model, Mode.CPU)
        manager.register(ref, "text", pool, "cpu", "fake-engine")
        installed, gateway = _OneModel(ref), GatewayMetrics(registry, "overhead")
        app = FastAPI()
        app.include_router(ChatRouter(InferenceService(
            manager, ModelResolver(installed), installed, gateway)).router())
        app.add_middleware(TelemetryMiddleware, metrics=gateway, routes=RouteLabel(app))
        listener = SideListener(app, host="127.0.0.1", port=0)
        url = f"http://127.0.0.1:{await listener.start()}"
        bench = [args.bench_python, "-m", "omnia_infer", "bench", "--model", model, "--quiet",
                 "--requests", str(args.requests), "--concurrency", str(args.concurrency),
                 "--max-tokens", str(args.max_tokens), "--warmup", "8"]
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

        return {"version": omnia_infer.__version__, "replicas": args.replicas,
                "requests": args.requests, "concurrency": args.concurrency,
                "overhead": overhead, "baseline_ttft_ms": summaries[0]["ttft_ms"],
                "gateway_ttft_ms": summaries[1]["ttft_ms"],
                "gateway_cpu_s_per_1k": round(cpu["gateway"] * 1000
                                              / summaries[1]["requests"]["completed"], 3)}
    finally:
        if listener is not None:
            await listener.stop()
        for engine in engines:
            engine.terminate()
            await engine.wait()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="overhead")
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--bench-python", default=sys.executable,
                        help="the interpreter whose omnia-infer runs bench (one with "
                             "--baseline-url, so 0.14's gateway is measured by the same bench)")
    print(json.dumps(asyncio.run(run(parser.parse_args(argv))), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
