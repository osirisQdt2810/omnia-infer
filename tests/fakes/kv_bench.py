"""The KV keys and index benchmark (1.1, D43): ``python -m tests.fakes.kv_bench``.

``micro`` (the default) times, in this process, each implementation of the KV path that the
native wheel replaces (the pure-Python oracle, and ``omnia_infer_kv`` when it is installed):

- ``route_us``: what the routing process does per precise route of a 150-block prompt over two
  candidates: the lane's packed keys read (``BlockKeys.unpack``), ``run`` on each candidate,
  then ``speculate`` on the chosen one;
- ``keys_us``: a lane keying a 150-block prompt (``BlockKeys.packed`` over an ``array('I')``);
- ``ingest_blocks_per_s``: an agent keying stored blocks (``KvKeyer``) in batches of 64 and a
  router's index storing them as ``KvFeed`` does; beside it, in the same rounds, 0.17's own
  measure (``overhead.py``'s, the Python index and a key parsed at a time) as
  ``ingest_0_17_blocks_per_s``, the baseline its bar is written against.

Each figure is the median of ``--rounds`` interleaved rounds. ``ceiling`` runs the CPU-ceiling
rig (``tests.fakes.ceiling --kv-local``, ``--workers`` gateway workers, every prompt keyed in
the supervisor's lanes) once per implementation and round, interleaved, loads it with
``omnia-infer bench`` processes, and reports the supervisor's CPU per request from its own
``/metrics`` (``omnia_infer_gateway_cpu_seconds{process="supervisor"}``). Both print one JSON
object.
"""

from __future__ import annotations

import argparse
import array
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Optional

#: The implementations, in the order each round runs them.
IMPLEMENTATIONS = ("python", "native")


def _use(implementation: str) -> Optional[Any]:
    """Make ``implementation`` the one this process runs; the native module, or None."""
    from omnia_infer.core.native import NativeKv

    module = None
    if implementation == "native":
        NativeKv.forget()
        module = NativeKv.load()
        if module is None:
            raise SystemExit("omnia_infer_kv is not installed (or OMNIA_INFER_KV_NATIVE=0)")
    NativeKv._loaded, NativeKv._tried = module, True
    return module


def _per_call(step: Callable[[], object], calls: int) -> float:
    began = time.perf_counter()
    for _ in range(calls):
        step()
    return (time.perf_counter() - began) / calls


def _route_us(blocks: int, calls: int) -> float:
    """One precise route's KV work, in µs: the keys read, two ``run`` and one ``speculate``."""
    from omnia_infer.inference.engines.kv import BlockKeys
    from omnia_infer.inference.serving.replicas.native_kv import NativeKvIndex

    rng = random.Random("route")
    tokens = array.array("I", (rng.randrange(150_000) for _ in range(blocks * 16)))
    packed = BlockKeys.packed("m", 16, tokens)
    index = NativeKvIndex.create()
    for key in ("a#1/1", "b#1/1"):
        index.reset(key, 16)
        index.stored(key, BlockKeys.unpack(packed)[:blocks * 2 // 3], 1, 16)

    def route() -> None:
        keys = BlockKeys.unpack(packed)
        index.run("a#1/1", keys)
        index.run("b#1/1", keys)
        index.speculate("a#1/1", keys)

    return _per_call(route, calls) * 1e6


def _keys_us(blocks: int, calls: int) -> float:
    from omnia_infer.inference.engines.kv import BlockKeys

    rng = random.Random("keys")
    tokens = array.array("I", (rng.randrange(150_000) for _ in range(blocks * 16)))
    return _per_call(lambda: BlockKeys.packed("m", 16, tokens), calls) * 1e6


def _ingest(blocks: int) -> float:
    """Blocks a second keyed by an agent and stored in a router's index (0.17's measure)."""
    import hashlib

    from omnia_infer.inference.agents.kv_relay import KvKeyer
    from omnia_infer.inference.engines.kv import BlockKeys, StoredBlocks
    from omnia_infer.inference.serving.replicas.native_kv import NativeKvIndex

    keyer, index = KvKeyer("m"), NativeKvIndex.create()
    index.reset("r/1", 16)
    hashes = [hashlib.sha256(str(i).encode()).digest() for i in range(blocks)]
    tokens = tuple(range(16 * 64))
    began = time.perf_counter()
    for start in range(0, blocks, 64):
        part = tuple(hashes[start:start + 64])
        events, _dropped, _size = keyer.key([StoredBlocks(
            part, hashes[start - 1] if start else None, tokens[:16 * len(part)], 16)])
        for event in events:
            index.stored("r/1", BlockKeys.parse_packed(event.stored.keys), 1, 16)
    return blocks / (time.perf_counter() - began)


def micro(args: argparse.Namespace) -> dict:
    from tests.fakes.overhead import _ingest_rate

    runs: dict[str, dict[str, list[float]]] = {}
    baseline: list[float] = []
    for _round in range(args.rounds):
        _use("python")
        baseline.append(_ingest_rate(args.ingest_blocks))
        for implementation in args.implementations:
            _use(implementation)
            out = runs.setdefault(implementation, {"route_us": [], "keys_us": [],
                                                   "ingest_blocks_per_s": []})
            out["route_us"].append(_route_us(args.blocks, args.calls))
            out["keys_us"].append(_keys_us(args.blocks, args.calls // 4 or 1))
            out["ingest_blocks_per_s"].append(_ingest(args.ingest_blocks))
    result: dict[str, Any] = {"blocks": args.blocks, "rounds": args.rounds,
                              "ingest_0_17_blocks_per_s": round(statistics.median(baseline))}
    for implementation, figures in runs.items():
        result[implementation] = {name: round(statistics.median(values), 2)
                                  for name, values in figures.items()}
    if {"python", "native"} <= runs.keys():
        python, native = result["python"], result["native"]
        result["native_over_python"] = {
            "route": round(native["route_us"] / python["route_us"], 3),
            "keys": round(native["keys_us"] / python["keys_us"], 3),
            "ingest": round(native["ingest_blocks_per_s"] / python["ingest_blocks_per_s"], 2),
            "ingest_over_0_17": round(native["ingest_blocks_per_s"]
                                      / result["ingest_0_17_blocks_per_s"], 2)}
    return result


# --- the ceiling rig -----------------------------------------------------------------------------
_SAMPLE = re.compile(r'^(?P<name>[a-z_]+)(?P<labels>\{[^}]*\})? (?P<value>\S+)$', re.M)


def _scrape(url: str, token: str) -> tuple[float, float]:
    """``(supervisor CPU seconds, requests answered)`` from the rig's ``/metrics``."""
    import httpx

    text = httpx.get(f"{url}/metrics", headers={"Authorization": f"Bearer {token}"},
                     timeout=30).text
    cpu = requests = 0.0
    for match in _SAMPLE.finditer(text):
        if match["name"] == "omnia_infer_gateway_cpu_seconds" \
                and 'process="supervisor"' in (match["labels"] or ""):
            cpu = float(match["value"])
        elif match["name"] == "omnia_infer_requests_total" \
                and 'route="/v1/chat/completions"' in (match["labels"] or ""):
            requests += float(match["value"])
    return cpu, requests


def _ceiling_once(args: argparse.Namespace, implementation: str) -> dict:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = {**os.environ, "OMNIA_INFER_KV_NATIVE": "1" if implementation == "native" else "0",
           "PYTHONPATH": os.pathsep.join([os.path.join(root, "src"), root,
                                          os.environ.get("PYTHONPATH", "")])}
    rig = subprocess.Popen(
        [sys.executable, "-m", "tests.fakes.ceiling", "--workers", str(args.workers),
         "--engines", str(args.engines), "--kv-local"], stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, env=env, text=True)
    try:
        serving = json.loads(rig.stdout.readline())
        assert serving.get("kv") == implementation, serving
        url, token = serving["url"], serving["token"]
        prompt = ("A lighthouse keeper finds a message in a bottle. " * 400)[:args.prompt_chars]
        bench = [sys.executable, "-m", "omnia_infer", "bench", "--url", url, "--model", "fake",
                 "--quiet", "--max-tokens", "1", *(["--prompt", prompt] if prompt else [])]
        bench_env = {**env, "OMNIA_INFER_API_KEY": token}
        subprocess.run([*bench, "--requests", "64", "--concurrency", "4"], env=bench_env,
                       check=True, capture_output=True)  # warm: lanes, prefix stores, workers
        cpu0, requests0 = _scrape(url, token)
        clients = [subprocess.Popen([*bench, "--requests", str(args.requests), "--concurrency",
                                     str(args.concurrency), "--warmup", "0"], env=bench_env,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                   for _ in range(args.clients)]
        for client in clients:
            client.wait()
        cpu1, requests1 = _scrape(url, token)
        return {"supervisor_cpu_us_per_request":
                round((cpu1 - cpu0) / max(requests1 - requests0, 1) * 1e6, 1),
                "requests": int(requests1 - requests0)}
    finally:
        rig.terminate()
        try:
            rig.wait(30)
        except subprocess.TimeoutExpired:
            rig.kill()


def ceiling(args: argparse.Namespace) -> dict:
    runs: dict[str, list[dict]] = {}
    for _round in range(args.rounds):
        for implementation in args.implementations:
            runs.setdefault(implementation, []).append(_ceiling_once(args, implementation))
    return {"workers": args.workers, "rounds": args.rounds, "prompt_chars": args.prompt_chars,
            **{implementation: {
                "supervisor_cpu_us_per_request": statistics.median(
                    r["supervisor_cpu_us_per_request"] for r in rounds),
                "each": rounds}
               for implementation, rounds in runs.items()}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="kv_bench")
    parser.add_argument("mode", nargs="?", choices=("micro", "ceiling"), default="micro")
    parser.add_argument("--implementations", nargs="+", choices=IMPLEMENTATIONS,
                        default=list(IMPLEMENTATIONS))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--blocks", type=int, default=150, help="micro: a prompt's blocks")
    parser.add_argument("--calls", type=int, default=20_000, help="micro: routes timed a round")
    parser.add_argument("--ingest-blocks", type=int, default=50_000)
    parser.add_argument("--workers", type=int, default=4, help="ceiling: gateway workers")
    parser.add_argument("--engines", type=int, default=8)
    parser.add_argument("--clients", type=int, default=4, help="ceiling: bench processes")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--requests", type=int, default=1000, help="ceiling: per client")
    parser.add_argument("--prompt-chars", type=int, default=4000,
                        help="ceiling: the prompt's length (0: bench's own)")
    args = parser.parse_args(argv)
    print(json.dumps(micro(args) if args.mode == "micro" else ceiling(args), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
