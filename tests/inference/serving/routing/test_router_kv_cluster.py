"""The 0.17 exit criterion, simulated in CI (D25, D26): a real ``WorkerPool`` over two in-process
fake engines, each with a prefix cache of C blocks that publishes vLLM's KV events, relayed by
``KvRelay`` (as ``LocalAgent`` lists its runs) into ``KvFeed``, so the router reads the engines'
own index; every prompt tokenised by an engine's ``/tokenize``.

The workload mixes 16 shared-prefix groups 1:1 with long unique "flusher" prompts, in a closed
loop of 8. The flushers evict groups unevenly, so a group's copy often survives on one replica
only: the approximate router (0.12's memory of what it sent where) keeps sending the group to
where it first went, the precise one to where it is held. Measured from the engines' own usage,
never from a clock: the hit rate (cached over prompt tokens) and a simulated TTFT (the uncached
tokens a request had to prefill)."""

from __future__ import annotations

import asyncio
import json
import random

import pytest

from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.core.process.loopback_port import LoopbackPort
from omnia_infer.inference.agents import KvRelay, LocalAgent
from omnia_infer.inference.engines import EngineKvEvents, WorkerLaunch
from omnia_infer.inference.serving.kv_feed import KvFeed
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.inference.serving.replicas.worker import Worker
from omnia_infer.server.bootstrap.commands.node.fake_engine import FakeEngineServer
from tests.helpers import FakeGroup
from tests.inference.serving.replicas.test_pool import CountingPlace

pytestmark = pytest.mark.timeout(170)

SEEDS = range(5)
REQUESTS = 600
IN_FLIGHT = 8
GROUPS = 16
#: Characters of a group's shared prompt, and of a flusher (the fake tokenizer: 4 a token).
GROUP_CHARS = 2048
FLUSH_CHARS = 1024
BLOCK = 16
#: Blocks each replica's cache holds: about a quarter of the groups beside the flushers' churn.
TIGHT = 250
ROOMY = 4096


def _bodies(seed: int) -> list[bytes]:
    rng = random.Random(seed)
    prefixes = [f"group {g} " + "".join(random.Random(g).choice("abcdefgh")
                                         for _ in range(GROUP_CHARS)) for g in range(GROUPS)]
    bodies = []
    for n in range(REQUESTS):
        if n % 2:
            text = f"flush {seed}-{n} " + "".join(rng.choice("ijklmnop")
                                                  for _ in range(FLUSH_CHARS))
            messages = [{"role": "user", "content": text}]
        else:
            messages = [{"role": "system", "content": prefixes[rng.randrange(GROUPS)]},
                        {"role": "user", "content": f"question {seed}-{n}"}]
        bodies.append(json.dumps({"messages": messages, "max_tokens": 1}).encode())
    return bodies


async def _run(monkeypatch, tmp_path, seed: int, blocks: int, precise: bool) -> tuple:
    """``(hit rate, mean uncached tokens, errors)`` of one run."""
    monkeypatch.setattr(KvRelay, "flush_seconds", 0.005)  # the engine's time scale, shrunk
    servers, tasks, endpoints = [], [], []
    for _ in range(2):
        endpoint = f"tcp://127.0.0.1:{LoopbackPort.any_free()}" if precise else ""
        server = FakeEngineServer(model="m", kv_blocks=blocks, block_tokens=BLOCK,
                                  kv_events=endpoint)
        started = asyncio.Event()
        tasks.append(asyncio.ensure_future(server.serve(started)))
        await started.wait()
        servers.append(server)
        endpoints.append(endpoint)

    def launch(worker, device):
        worker.port = servers[device.index].port
        worker.launch_spec = worker._launch_factory(worker.port, device, worker.offload)
        worker._group, worker._device = FakeGroup(), device
        return worker._group

    async def ready(worker, group):
        return None

    monkeypatch.setattr(Worker, "_launch", launch)
    monkeypatch.setattr(Worker, "_wait_until_ready", ready)
    pool = WorkerPool("m", 1000, tmp_path, max_replicas=2, max_concurrency=4,
                      routing=RoutingSettings(),
                      launch_factory=lambda port, device, offload: WorkerLaunch(
                          ("fake",), kv_events=EngineKvEvents(
                              endpoints[device.index], "vllm", "", "/tokenize")
                          if precise else None))
    for index in range(2):
        worker, _queue = pool._new_replica()
        worker.begin(CountingPlace(index=index), pool.load_wait_seconds)
        await worker.started()
    agent = LocalAgent({}, workers=lambda: pool.workers)
    relay = asyncio.ensure_future(KvRelay(agent.kv_runs, KvFeed(lambda: [pool]).publish).run())
    if precise:  # until both streams are heard: a first batch resets each
        for worker in pool.workers:
            await servers[pool.workers.index(worker)].cache.flush()
        for _ in range(500):
            if pool.chooser.memory.kv.live([f"{w.replica_id}/{w.generation}"
                                            for w in pool.workers]):
                break
            servers[0].cache.clear()
            servers[1].cache.clear()
            await servers[0].cache.flush()
            await servers[1].cache.flush()
            await asyncio.sleep(0.01)
    bodies = iter(_bodies(seed))
    prompt = cached = errors = 0

    async def client():
        nonlocal prompt, cached, errors
        for body in bodies:
            try:
                response, _worker = await pool.forward(
                    CountingPlace(), "POST", "/v1/chat/completions", body,
                    {"content-type": "application/json"})
                usage = response.json()["usage"]
            except Exception:  # noqa: BLE001 - counted, and asserted to be none
                errors += 1
                continue
            prompt += usage["prompt_tokens"]
            cached += usage["prompt_tokens_details"]["cached_tokens"]

    try:
        await asyncio.gather(*(client() for _ in range(IN_FLIGHT)))
    finally:
        relay.cancel()
        for task in tasks:
            task.cancel()
        await asyncio.gather(relay, *tasks, return_exceptions=True)
    return cached / prompt, (prompt - cached) / REQUESTS, errors


async def test_precise_routing_beats_the_approximate_one_under_eviction(monkeypatch, tmp_path):
    """Over 5 seeds: no error; the hit rate at least 0.10 higher on average (and higher on every
    seed); the simulated TTFT at least 15% lower on average. The approximate router's luck
    depends on timing (which replica a load tie sends a group to), so the bar is held on the
    mean, each seed only in direction: deterministic on a slow runner too."""
    runs = [(await _run(monkeypatch, tmp_path, seed, TIGHT, precise=False),
             await _run(monkeypatch, tmp_path, seed, TIGHT, precise=True)) for seed in SEEDS]
    assert all(a[2] == p[2] == 0 for a, p in runs)
    assert all(p[0] > a[0] for a, p in runs), runs
    assert sum(p[0] - a[0] for a, p in runs) / len(runs) >= 0.10, runs
    assert sum(p[1] for _a, p in runs) <= 0.85 * sum(a[1] for a, _p in runs), runs


async def test_control_with_room_for_every_group_both_hit_alike(monkeypatch, tmp_path):
    """With room for every group nothing is evicted, and the gain all but goes: the mean over
    the seeds within 0.04 (measured about 0.026: the precise router still spills a group to a
    second replica a little less), against 0.10 or more above."""
    gaps = [(await _run(monkeypatch, tmp_path, seed, ROOMY, precise=True))[0]
            - (await _run(monkeypatch, tmp_path, seed, ROOMY, precise=False))[0]
            for seed in SEEDS]
    assert abs(sum(gaps) / len(gaps)) <= 0.04, gaps


def test_the_workload_is_the_same_in_every_run():
    assert _bodies(3) == _bodies(3) and _bodies(3) != _bodies(4)
