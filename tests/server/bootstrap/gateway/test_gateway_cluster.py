"""A multi-process gateway keeps one process's guarantees across its workers (0.18, D29): three
real gateway worker processes on one shared socket, the supervisor and two replicas' fake engines
(two slots and a room of four each) in this loop, every request on a connection of its own (any
worker may take it). Nothing is timed: requests are held at the engines and let go by the test,
so each assertion is about counts and order, the same on a slow runner.

1. Global concurrency: at three times the slots, no engine ever holds more than its two.
2. Global D17: with the rooms full, exactly the requests beyond them are refused, and only then.
3. Global fairness (D23): a quiet tenant's requests take a noisy one's places and are served
   in its fair turn (the first at the next free slot), never refused.
4. Global quotas (D24): a tenant's requests a minute and requests at once hold over every worker.
5. Affinity: a shared-prefix workload hits the engines' prefix caches as in one process.
6. Merged metrics: the requests counted are the requests sent.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import random
import time

import httpx
import pytest

from omnia_infer.server.bootstrap.container import Container
from omnia_infer.server.bootstrap.gateway.single.process import SingleProcessGateway
from tests.fakes.gateway_cluster import ClusterEngine, FakeGatewayCluster, seed_pool

pytestmark = pytest.mark.timeout(300)
TENANTS = ('[tenants]\n\n[tenants."metered"]\nrequests_per_minute = 60\n\n'
           '[tenants."paired"]\nconcurrent = 2\n')


async def _chat(cluster_url: str, token: str, *, user: str = "", content: str = "hi",
                stream: bool = False) -> httpx.Response:
    """One request on a connection of its own."""
    body = {"model": "fake", "max_tokens": 1, "user": user,
            "messages": [{"role": "user", "content": content}]}
    if stream:
        body["stream"] = True
    async with httpx.AsyncClient(base_url=cluster_url, timeout=120.0,
                                 headers={"Authorization": f"Bearer {token}"}) as client:
        return await client.post("/v1/chat/completions", json=body)


async def _until(done, timeout: float = 60.0) -> None:
    await FakeGatewayCluster.until(done, timeout)


@contextlib.asynccontextmanager
async def _running(gateway: FakeGatewayCluster, engines: list[ClusterEngine]):
    """The cluster up; at the end every held request let go before the workers drain (a
    drain waits for them), then the engines stopped."""
    try:
        async with gateway:
            try:
                yield
            finally:
                for engine in engines:
                    if engine.step is not None:
                        for _ in range(1000):
                            engine.step.release()
    finally:
        for engine in engines:
            engine.task.cancel()
        await asyncio.gather(*(e.task for e in engines), return_exceptions=True)


@pytest.fixture
def cluster(tmp_path):
    made = []

    def make(config: str = "", workers: int = 3) -> FakeGatewayCluster:
        built = FakeGatewayCluster(tmp_path / f"home-{len(made)}", workers=workers,
                                   config=config)
        made.append(built)
        return built

    return make


def _code(response: httpx.Response) -> str:
    return response.json()["error"]["code"] if response.status_code != 200 else "ok"


async def test_no_engine_ever_holds_more_than_its_slots(cluster):
    gateway = cluster()
    engines = [ClusterEngine(tokens=1), ClusterEngine(tokens=1)]
    pool = await seed_pool(gateway.container, "fake", engines)
    token = gateway.container.tokens.issue("load")
    async with _running(gateway, engines):
        answers = await asyncio.gather(*(_chat(gateway.url, token) for _ in range(12)))
        assert [a.status_code for a in answers] == [200] * 12
        assert max(e.peak for e in engines) <= 2
        assert sum(e.served for e in engines) == 12
        await _until(lambda: pool.in_flight() == 0 and pool.waiting() == 0)
        text = await gateway.container.render_metrics()
        served = sum(float(line.rsplit(" ", 1)[1]) for line in text.splitlines()
                     if line.startswith("omnia_infer_requests_total{")
                     and 'route="/v1/chat/completions"' in line)
        assert served == 12  # 6. every worker's count summed in


async def test_exactly_the_requests_beyond_every_room_are_refused(cluster):
    gateway = cluster()
    engines = [ClusterEngine(tokens=1, stepped=True), ClusterEngine(tokens=1, stepped=True)]
    pool = await seed_pool(gateway.container, "fake", engines)
    token = gateway.container.tokens.issue("load")
    async with _running(gateway, engines):
        sent = [asyncio.ensure_future(_chat(gateway.url, token)) for _ in range(15)]
        await _until(lambda: sum(e.running for e in engines) == 4 and pool.waiting() == 8
                     and sum(s.done() for s in sent) == 3)
        refused = [s.result() for s in sent if s.done()]
        assert [(r.status_code, _code(r)) for r in refused] == [(503, "queue_full")] * 3
        assert all(q.full for q in pool._queues)
        for engine in engines:
            for _ in range(12):
                engine.step.release()
        answers = await asyncio.gather(*sent)
        assert sum(a.status_code == 200 for a in answers) == 12


async def test_a_quiet_tenant_takes_noisy_places_and_is_served_next(cluster):
    gateway = cluster("[tenants]\n")
    engine = ClusterEngine(tokens=1, stepped=True)
    pool = await seed_pool(gateway.container, "fake", [engine], sequence_limit=2, depth=4)
    noisy = gateway.container.tokens.issue("noisy")
    quiet = gateway.container.tokens.issue("quiet")
    async with _running(gateway, [engine]):
        flood = [asyncio.ensure_future(_chat(gateway.url, noisy, user="noisy"))
                 for _ in range(24)]
        await _until(lambda: engine.running == 2 and pool.waiting() == 4
                     and sum(f.done() for f in flood) == 18)
        asked = [asyncio.ensure_future(_chat(gateway.url, quiet, user="quiet"))
                 for _ in range(2)]
        await _until(lambda: sum(f.done() for f in flood) == 20)
        displaced = [f.result() for f in flood if f.done()]
        assert sorted(_code(r) for r in displaced).count("queue_full") == 20
        assert sum(r.json()["error"].get("reason") == "fair_share" for r in displaced) == 2
        for served in range(1, 4):
            engine.step.release()
            await _until(lambda served=served: len(engine.arrived) == 2 + served)
        # The next free slot is quiet's; its second, a fair turn later (a tie with an older
        # noisy start tag goes to the older), never behind the noisy tenant's backlog.
        assert engine.arrived[2] == "quiet" and engine.arrived[2:5].count("quiet") == 2
        for _ in range(10):
            engine.step.release()
        assert [a.status_code for a in await asyncio.gather(*asked)] == [200, 200]
        await asyncio.gather(*flood)


async def test_a_tenants_quotas_hold_over_every_worker(cluster):
    gateway = cluster(TENANTS)
    fast, held = ClusterEngine(tokens=1), ClusterEngine(tokens=1, stepped=True)
    await seed_pool(gateway.container, "fake", [fast], sequence_limit=8, depth=64)
    await seed_pool(gateway.container, "held", [held], sequence_limit=8, depth=64)
    metered = gateway.container.tokens.issue("metered")
    paired = gateway.container.tokens.issue("paired")
    async with _running(gateway, [fast, held]):
        answers, began = [], time.monotonic()
        for _batch in range(9):
            answers += await asyncio.gather(*(_chat(gateway.url, metered, user="metered")
                                              for _ in range(10)))
        admitted = sum(a.status_code == 200 for a in answers)
        # A minute's 60, and what the bucket refilled meanwhile (one a second): never more.
        assert 0 < admitted <= 60 + math.ceil(time.monotonic() - began)
        assert {_code(a) for a in answers if a.status_code != 200} == {"rate_limited"}

        async def held_chat():
            body = {"model": "held", "max_tokens": 1, "user": "paired",
                    "messages": [{"role": "user", "content": "x"}]}
            async with httpx.AsyncClient(base_url=gateway.url, timeout=120.0, headers={
                    "Authorization": f"Bearer {paired}"}) as client:
                return await client.post("/v1/chat/completions", json=body)

        pairs = [asyncio.ensure_future(held_chat()) for _ in range(6)]
        await _until(lambda: held.running == 2 and sum(p.done() for p in pairs) == 4)
        assert held.peak_by["paired"] == 2
        for _ in range(6):
            held.step.release()
        codes = [_code(p) for p in await asyncio.gather(*pairs)]
        assert codes.count("ok") == 2 and codes.count("rate_limited") == 4
        assert held.peak_by["paired"] == 2


def _workload(seed: int = 7) -> list[str]:
    """Four groups sharing a long prefix each, in a seeded order."""
    rng = random.Random(seed)
    prefixes = [f"group {g}: " + "a shared context of this group " * 120 for g in range(4)]
    prompts = [prefixes[rng.randrange(4)] + f" question {i}" for i in range(48)]
    rng.shuffle(prompts)
    return prompts


async def _hit_rate(url_or_app, token: str, engines: list[ClusterEngine]) -> float:
    for prompt in _workload():
        if isinstance(url_or_app, str):
            response = await _chat(url_or_app, token, content=prompt)
        else:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=url_or_app),
                                         base_url="http://gw", headers={
                                             "Authorization": f"Bearer {token}"}) as client:
                # in process (ASGI) httpx has no timeout of its own: bounded here
                response = await asyncio.wait_for(client.post("/v1/chat/completions", json={
                    "model": "fake", "max_tokens": 1,
                    "messages": [{"role": "user", "content": prompt}]}), 60)
        assert response.status_code == 200
    return sum(e.hits for e in engines) / sum(e.queries for e in engines)


async def test_a_shared_prefix_workload_hits_the_caches_as_in_one_process(cluster, tmp_path):
    single = Container(tmp_path / "single")
    single_engines = [ClusterEngine(tokens=1, kv_blocks=512) for _ in range(2)]
    await seed_pool(single, "fake", single_engines)
    token = single.tokens.issue("t")
    try:
        app = SingleProcessGateway(single, host="127.0.0.1", port=0).app()
        expected = await _hit_rate(app, token, single_engines)
    finally:
        for engine in single_engines:
            engine.task.cancel()
        await asyncio.gather(*(e.task for e in single_engines), return_exceptions=True)
    gateway = cluster()
    engines = [ClusterEngine(tokens=1, kv_blocks=512) for _ in range(2)]
    await seed_pool(gateway.container, "fake", engines)
    token = gateway.container.tokens.issue("t")
    async with _running(gateway, engines):
        measured = await _hit_rate(gateway.url, token, engines)
    assert expected > 0.5 and abs(measured - expected) <= 0.02, (measured, expected)



async def _keyed_hit_rate(app_or_url, token: str, engines: list[ClusterEngine]):
    rate = await _hit_rate(app_or_url, token, engines)
    return rate, sum(e.tokenize_calls for e in engines)


async def test_the_supervisor_keys_prompts_as_one_process_does(cluster, tmp_path):
    """0.19 (D31): with the routing process's tokenizer, one process routes precisely with no
    ``/tokenize`` call but its shadow checks (at most 32), hitting the caches as the engine's own
    ``/tokenize`` would; three workers send their prompts to the supervisor, which keys them in
    real tokenizer lanes and hits the caches as one process does; no shadow check differs."""
    pytest.importorskip("tokenizers")
    pytest.importorskip("jinja2")
    from omnia_infer.inference.serving.prompts import TokenizerFiles, TokenizerPool
    from tests.fakes.gateway_cluster import key_locally
    from tests.fakes.tokenizer_files import InlineLanes, build

    files = TokenizerFiles.of(build("byte_level", tmp_path / "tokenizer"))
    single_rates = {}
    for name in ("engine", "local"):
        single = Container(tmp_path / f"single-{name}")
        engines = [ClusterEngine(tokens=1, kv_blocks=512, tokenizer=files.directory)
                   for _ in range(2)]
        pool = await seed_pool(single, "fake", engines)
        key_locally(pool, files, InlineLanes())
        if name == "engine":
            pool.prompts = None  # the engine's /tokenize alone: 0.18's keying
        token = single.tokens.issue("t")
        try:
            app = SingleProcessGateway(single, host="127.0.0.1", port=0).app()
            single_rates[name] = await _keyed_hit_rate(app, token, engines)
            assert name == "engine" or pool.prompts.local  # no shadow check differed
        finally:
            for engine in engines:
                engine.task.cancel()
            await asyncio.gather(*(e.task for e in engines), return_exceptions=True)
    (engine_rate, engine_calls), (local_rate, local_calls) = (single_rates["engine"],
                                                             single_rates["local"])
    assert engine_calls == len(_workload()) and local_calls <= 32
    assert engine_rate > 0.5 and abs(local_rate - engine_rate) <= 0.01, single_rates
    gateway = cluster()
    engines = [ClusterEngine(tokens=1, kv_blocks=512, tokenizer=files.directory)
               for _ in range(2)]
    pool = await seed_pool(gateway.container, "fake", engines)
    lanes = TokenizerPool(1)
    lanes.timeout_seconds = 60.0  # a slow runner's first lane start: keyed, never skipped
    key_locally(pool, files, lanes)
    token = gateway.container.tokens.issue("t")
    try:
        async with _running(gateway, engines):
            measured, calls = await _keyed_hit_rate(gateway.url, token, engines)
    finally:
        await lanes.aclose()
    assert pool.prompts.local and calls <= 32
    assert abs(measured - local_rate) <= 0.02, (measured, local_rate)
