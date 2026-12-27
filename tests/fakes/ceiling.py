"""The gateway's CPU-ceiling rig (0.18): ``python -m tests.fakes.ceiling``.

It serves one model, ``fake``, whose replicas are ``omnia-infer fake-engine`` processes (no
model: only what the gateway adds is measured), through the real ``ServerRunner``: one process
(``--workers 1``), or a supervisor and N gateway workers. It prints one JSON line once it serves
(``{"event": "serving", "url", "token", "pid", "engines", "engine_ports"}``) and
then serves until it is stopped; ``bench`` processes, started apart, give it the load.

With ``--engine-cpus`` (Linux) the engines are pinned there with ``taskset``, apart from the
gateway's own cores (the rig itself is pinned by whoever starts it). With ``--kv-local`` (0.19, D31)
the engines keep a prefix cache and tokenise with real tokenizer files (``--tokenizer-dir``, else a
synthetic byte-level tokenizer built for the run), the pool's replicas read as streaming KV events,
and the routing process (the supervisor, with workers) keys every prompt in its own tokenizer lanes:
the supervisor's CPU then includes the keying, and its serving line says which KV keys and index
it runs (``"kv": "rust"`` or ``"python"``, 1.1, D43; ``kv_bench ceiling`` reads it). The chaos
tests run it as a real supervisor process.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path


class _Running:
    pid = 0

    def __init__(self) -> None:
        self.code = None

    def poll(self):
        return self.code

    def terminate(self) -> None:
        self.code = 0

    kill = terminate

    async def exited(self, within: float) -> bool:
        return True

    async def gone(self, within: float) -> bool:
        return True


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_for(port: int) -> None:
    for _ in range(400):
        with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), 0.5):
            return
        time.sleep(0.05)
    raise RuntimeError(f"no engine listens on {port}")


def _engines(args: argparse.Namespace) -> tuple[list[int], list[subprocess.Popen]]:
    prefix = ["taskset", "-c", args.engine_cpus] if args.engine_cpus else []
    local = getattr(args, "tokenizer_dir", "")
    kv = ["--kv-blocks", "100000", "--tokenizer", local] if local else []
    ports = [_free_port() for _ in range(args.engines)]
    processes = [subprocess.Popen(
        [*prefix, sys.executable, "-m", "omnia_infer", "fake-engine", "--port", str(port),
         "--model", "fake", "--tokens", str(args.tokens), "--tokens-per-s",
         str(args.tokens_per_s), *kv], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL) for port in ports]
    for port in ports:
        _wait_for(port)
    return ports, processes


def _seed(container, ports: list[int], sequence_limit: int, depth: int):
    """One pool of the engines' replicas, ``fake`` on the CPU, its rooms ``depth`` deep."""
    from omnia_infer.client.schemas.values import Mode, ModelRef
    from omnia_infer.core.home.tables import RoutingSettings
    from omnia_infer.inference.serving.replicas.pool import WorkerPool

    logs = Path(tempfile.mkdtemp(prefix="ceiling-"))
    pool = WorkerPool("fake", 0, logs, launch_factory=lambda port, device, offload: None,
                      max_concurrency=sequence_limit, max_replicas=len(ports),
                      routing=RoutingSettings() if len(ports) > 1 else None,
                      fair_queues=container.tenancy)
    for port in ports:
        worker, queue = pool._new_replica()
        worker.port, worker._group = port, _Running()
        queue.depth = depth
    ref = ModelRef("fake", Mode.CPU)
    container.model_manager.register(ref, "text", pool, "cpu", "fake-engine")
    resolve = container.installed_models.resolve
    container.installed_models.resolve = (
        lambda kind, model, mode=None: ref if model in ("fake", "") else resolve(kind, model,
                                                                                mode))
    return pool


def _key_locally(container, pool, directory: str) -> None:
    """0.19: the pool's replicas read as streaming KV events, its prompts keyed in the
    container's own tokenizer lanes (closed with it)."""
    from omnia_infer.inference.serving.prompts import TokenizerFiles, TokenizerPool
    from tests.fakes.gateway_cluster import key_locally

    container.tokenizer_pool = TokenizerPool()
    key_locally(pool, TokenizerFiles.of(Path(directory)), container.tokenizer_pool)


def run(args: argparse.Namespace) -> int:
    from omnia_infer.server.bootstrap.container import Container
    from omnia_infer.server.bootstrap.runner import ServerRunner

    home = Path(args.home) if args.home else Path(tempfile.mkdtemp(prefix="ceiling-home-"))
    home.mkdir(parents=True, exist_ok=True)
    if args.config:
        (home / "config.toml").write_text(args.config, encoding="utf-8")
    if args.kv_local and not args.tokenizer_dir:
        from tests.fakes.tokenizer_files import build

        args.tokenizer_dir = str(build("byte_level", Path(tempfile.mkdtemp(
            prefix="ceiling-tok-")) / "t"))
    ports, engines = _engines(args)
    # uvicorn stops gracefully on SIGTERM, then raises it again: end here, engines last.
    signal.signal(signal.SIGTERM, lambda *_args: sys.exit(0))
    try:
        container = Container(home, workers=args.workers)
        token = container.tokens.issue(f"ceiling-{os.getpid()}")
        pool = _seed(container, ports, args.sequence_limit, args.depth)
        if args.kv_local:
            _key_locally(container, pool, args.tokenizer_dir)
        port = args.port or _free_port()
        line = {"event": "serving", "url": f"http://127.0.0.1:{port}", "token": token,
                "pid": os.getpid(), "engines": [e.pid for e in engines], "engine_ports": ports}
        if args.kv_local:
            from omnia_infer.core.kv_keys import KvKeysSelector

            line["kv"] = KvKeysSelector.implementation()
        print(json.dumps(line), flush=True)
        return ServerRunner(container, port=port).run()
    finally:
        for engine in engines:
            engine.terminate()
        for engine in engines:
            with contextlib.suppress(subprocess.TimeoutExpired):
                engine.wait(10)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="ceiling")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--engines", type=int, default=8)
    parser.add_argument("--sequence-limit", type=int, default=64)
    parser.add_argument("--depth", type=int, default=256)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--tokens-per-s", type=float, default=0.0)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--home", default="")
    parser.add_argument("--config", default="", help="the scratch home's config.toml")
    parser.add_argument("--engine-cpus", default="", help="Linux: pin the engines here")
    parser.add_argument("--kv-local", action="store_true",
                        help="0.19: prompts keyed in the routing process's tokenizer lanes")
    parser.add_argument("--tokenizer-dir", default="",
                        help="the tokenizer files for --kv-local (else a synthetic one)")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
