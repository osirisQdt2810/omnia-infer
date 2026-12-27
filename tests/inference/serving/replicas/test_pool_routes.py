"""``WorkerPool`` and the route table: it chooses over the row its source gives (a row listing
one of two running replicas sends everything there), its own row while unregistered, never
reads the body of a one-replica pool, and its own row says its replicas, limits and drain."""

from __future__ import annotations

import dataclasses

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.inference.engines.gauges import EngineLoad
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.inference.serving.routing import RouteRequest
from omnia_infer.inference.serving.routing.table.routes import RouteState, RouteTableSnapshot
from omnia_infer.inference.serving.routing.table.source import RecordedRouteTableSource
from tests.helpers import FakeWorkers, until
from tests.inference.serving.replicas.test_pool import CountingPlace

REF = ModelRef("m", Mode.GPU)


def _pool(tmp_path, **kwargs) -> WorkerPool:
    return WorkerPool("m", 1000, tmp_path, launch_factory=lambda port, device, offload: None,
                      max_replicas=2, max_concurrency=4, **kwargs)


async def _running(pool: WorkerPool, n: int = 2) -> None:
    for index in range(n):
        worker, _queue = pool._new_replica()
        worker.begin(CountingPlace(index=index), pool.load_wait_seconds)
        await worker.started()


async def test_it_chooses_over_the_row_its_source_gives(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool = _pool(tmp_path, routing=RoutingSettings())
    await _running(pool)
    own = pool.model_routes(REF)
    only_second = dataclasses.replace(own, replicas=own.replicas[1:])
    pool.ref, pool.route_source = REF, RecordedRouteTableSource(
        [RouteTableSnapshot(1, 1, (only_second,))])
    pool.workers[1].streams = 3  # busier: the least loaded would be the first
    for _ in range(3):
        worker, _queue = await pool.pick(CountingPlace(), None, RouteRequest())
        assert worker is pool.workers[1]


async def test_unregistered_or_missing_from_the_table_it_uses_its_own_row(tmp_path,
                                                                          monkeypatch):
    FakeWorkers(monkeypatch)
    pool = _pool(tmp_path, routing=RoutingSettings())
    await _running(pool)
    pool.workers[0].streams = 3
    worker, _queue = await pool.pick(CountingPlace(), None, RouteRequest())
    assert worker is pool.workers[1]
    pool.ref, pool.route_source = REF, RecordedRouteTableSource([RouteTableSnapshot(1, 1)])
    worker, _queue = await pool.pick(CountingPlace(), None, RouteRequest())
    assert worker is pool.workers[1]


async def test_one_replica_never_reads_the_body(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)

    def never(cls, body, headers):
        raise AssertionError("read with no profile")

    monkeypatch.setattr(RouteRequest, "of", classmethod(never))
    pool = WorkerPool("m", 1000, tmp_path, launch_factory=lambda port, device, offload: None)
    for _ in range(2):
        response, _worker = await pool.forward(CountingPlace(), "POST", "/x", b'{"a": 1}', {})
        assert response == "m on nvidia:0"


async def test_its_own_row(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool = _pool(tmp_path, routing=RoutingSettings(saturation="enforce"))
    pool.load_wait_seconds = 60.0
    await _running(pool, 1)
    first = pool.workers[0]
    row = pool.model_routes(REF, "text", "vllm", loads={first.replica_id: EngineLoad(2)})
    assert (row.model, row.mode, row.kind, row.engine, row.max_replicas) == ("m", "gpu", "text",
                                                                           "vllm", 2)
    assert row.profile.saturation == "enforce" and not row.draining
    assert (row.limits.sequence_limit, row.limits.queue_depth,
            row.limits.load_wait_seconds) == (4, 16, 60.0)
    [replica] = row.replicas
    assert replica.key == pool._key(first) and replica.state is RouteState.READY
    assert (replica.device, replica.device_kind) == ("nvidia:0", "nvidia")
    assert (replica.base_url, replica.proxied) == first.address()
    assert replica.base_url == f"http://127.0.0.1:{first.port}" and not replica.proxied
    assert replica.gauges.requests_running == 2 and replica.gauges.kv_usage is None
    pool.drain()
    assert pool.model_routes(REF).draining
    assert WorkerPool("m", 1, tmp_path, launch_factory=None).model_routes(REF).profile is None


async def test_a_starting_replica_is_listed_as_starting(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    fakes.ready["m"].clear()
    pool = _pool(tmp_path, routing=RoutingSettings())
    worker, _queue = pool._new_replica()
    start = worker.begin(CountingPlace(), pool.load_wait_seconds)
    await until(lambda: fakes.launched)
    assert [r.state for r in pool.model_routes(REF).replicas] == [RouteState.STARTING]
    fakes.ready["m"].set()
    await start


async def test_a_fair_pool_writes_fair_queuing_and_hands_the_flow_to_its_rooms(tmp_path,
                                                                                monkeypatch):
    from omnia_infer.inference.serving.replicas.fairness import Flow

    fakes = FakeWorkers(monkeypatch)
    pool = WorkerPool("m", 1000, tmp_path, launch_factory=lambda port, device, offload: None,
                      fair_queues=True)
    assert pool.model_routes(ModelRef("m", Mode.GPU)).limits.fair_queuing is True
    plain = WorkerPool("m", 1000, tmp_path, launch_factory=lambda port, device, offload: None)
    assert plain.model_routes(ModelRef("m", Mode.GPU)).limits.fair_queuing is False
    seen = []
    flow = Flow("team-a", 2.0, 0)
    await pool.forward(CountingPlace(), "POST", "/x", b"", {}, flow=flow)
    queue = pool._queues[0]
    assert queue.fair
    original = queue.admit
    queue.admit = lambda f=None: (seen.append(f), original(f))[1]
    await pool.forward(CountingPlace(), "POST", "/x", b"", {}, flow=flow)
    assert seen == [flow] and fakes is not None


# --- 0.17: the engine tokenises for the router (D26) --------------------------------------------
class FakeTokenizer:
    """Answers with fixed block keys (or None), recording each call."""

    def __init__(self, found=((1, 2, 3), 48)) -> None:
        self.found = found
        self.calls = []

    async def blocks(self, worker, source, path, body, model, block_tokens, meter):
        self.calls.append((worker.replica_id, path, model, block_tokens))
        return self.found


def _engine_only(pool, tokenizer):
    """``pool`` keyed by ``tokenizer`` as its engine's ``/tokenize`` (0.18's path)."""
    from omnia_infer.inference.serving.prompts.keyer import PromptKeyer

    pool.prompts = PromptKeyer("m", None, None, tokenizer, local=False)
    return tokenizer


def _kv_pool(tmp_path):
    from omnia_infer.inference.engines.kv.source import EngineKvEvents
    from omnia_infer.inference.engines.launch import WorkerLaunch

    source = EngineKvEvents("tcp://127.0.0.1:9", "vllm", "", "/tokenize")
    return WorkerPool("m", 1000, tmp_path, max_replicas=2, max_concurrency=4,
                      routing=RoutingSettings(),
                      launch_factory=lambda port, device, offload: WorkerLaunch(
                          ("engine",), kv_events=source))


LONG = b'{"prompt": "' + b"a" * 1100 + b'"}'


async def test_a_long_prompt_is_tokenised_once_the_engines_stream(tmp_path, monkeypatch):
    from omnia_infer.core.telemetry import RequestContext

    FakeWorkers(monkeypatch)
    pool = _kv_pool(tmp_path)
    await _running(pool)
    tokenizer = _engine_only(pool, FakeTokenizer())
    await pool.forward(CountingPlace(), "POST", "/v1/completions", LONG, {})
    assert tokenizer.calls == []  # nothing live yet: approximate, no call
    kv = pool.chooser.memory.kv
    for worker in pool.workers:
        kv.reset(f"{worker.replica_id}/{worker.generation}", 16)
    kv.stored(f"{pool.workers[1].replica_id}/{pool.workers[1].generation}", [1, 2], 1)
    context, token = RequestContext.begin(None)
    try:
        _response, worker = await pool.forward(CountingPlace(), "POST", "/v1/completions",
                                               LONG, {})
    finally:
        RequestContext.end(token)
    assert worker is pool.workers[1]  # it holds the prompt's first two blocks
    assert tokenizer.calls == [(pool.workers[0].replica_id, "/v1/completions", "m", 16)]
    assert context.prefix == (32, 48)


async def test_a_short_prompt_or_no_answer_routes_as_before(tmp_path, monkeypatch):
    from omnia_infer.core.telemetry import RequestContext

    FakeWorkers(monkeypatch)
    pool = _kv_pool(tmp_path)
    await _running(pool)
    for worker in pool.workers:
        pool.chooser.memory.kv.reset(f"{worker.replica_id}/{worker.generation}", 16)
    tokenizer = _engine_only(pool, FakeTokenizer(found=None))
    await pool.forward(CountingPlace(), "POST", "/v1/completions", b'{"prompt": "hi"}', {})
    assert tokenizer.calls == []
    context, token = RequestContext.begin(None)
    try:
        await pool.forward(CountingPlace(), "POST", "/v1/completions", LONG, {})
    finally:
        RequestContext.end(token)
    assert len(tokenizer.calls) == 1 and context.prefix is None


async def test_the_index_keeps_only_the_pools_runs(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool = _kv_pool(tmp_path)
    await _running(pool)
    kv = pool.chooser.memory.kv
    kv.reset("gone#9/1", 16)
    await pool.pick(CountingPlace(), None, RouteRequest())
    assert kv.blocks("gone#9/1") is None


async def test_a_completion_of_token_ids_is_keyed_too(tmp_path, monkeypatch):
    """Its prompt reads as no text (no chunk), yet its own ids key it, with no call."""
    from omnia_infer.core.telemetry import RequestContext

    FakeWorkers(monkeypatch)
    pool = _kv_pool(tmp_path)
    await _running(pool)
    for worker in pool.workers:
        pool.chooser.memory.kv.reset(f"{worker.replica_id}/{worker.generation}", 16)
    tokenizer = _engine_only(pool, FakeTokenizer())
    context, token = RequestContext.begin(None)
    try:
        await pool.forward(CountingPlace(), "POST", "/v1/completions",
                           b'{"prompt": [' + b", ".join(b"7" for _ in range(32)) + b"]}", {})
    finally:
        RequestContext.end(token)
    assert tokenizer.calls == [] and context.prefix == (0, 32)


async def test_a_retiring_replicas_engine_is_never_asked_to_tokenise(tmp_path, monkeypatch):
    """1.0 (review): a replica whose agent drains takes no prompt traffic, its /tokenize
    included: the other replica's engine is asked."""
    FakeWorkers(monkeypatch)
    pool = _kv_pool(tmp_path)
    await _running(pool)
    for worker in pool.workers:
        pool.chooser.memory.kv.reset(f"{worker.replica_id}/{worker.generation}", 16)
    tokenizer = _engine_only(pool, FakeTokenizer())
    pool.workers[1].streams = 2  # busier: the least loaded would be the first, which retires
    pool.workers[0].retiring = True
    await pool.keyed(RouteRequest(chunks=(1,)), "/v1/completions", LONG)
    assert [replica for replica, *_rest in tokenizer.calls] == [pool.workers[1].replica_id]


async def test_a_deferred_tokenize_is_bound_to_the_run_it_was_keyed_on(tmp_path, monkeypatch):
    """Review: a fallback or shadow call that runs after its replica's run ended (retired and
    unloaded, or started again) is refused, never sent to the next run."""
    import httpx

    FakeWorkers(monkeypatch)
    pool = _kv_pool(tmp_path)
    await _running(pool)
    for worker in pool.workers:
        pool.chooser.memory.kv.reset(f"{worker.replica_id}/{worker.generation}", 16)
    engines = []

    class Keeping(FakeTokenizer):
        async def blocks(self, worker, source, path, body, model, block_tokens, meter):
            engines.append(worker)
            return await super().blocks(worker, source, path, body, model, block_tokens, meter)

    _engine_only(pool, Keeping())
    await pool.keyed(RouteRequest(chunks=(1,)), "/v1/completions", LONG)
    (engine,) = engines
    asked = next(w for w in pool.workers if w.replica_id == engine.replica_id)
    asked.generation += 1  # its run ended and another began
    with pytest.raises(httpx.ConnectError):
        await engine.send("POST", "/tokenize", b"{}", {})
