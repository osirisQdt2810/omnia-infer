"""``RoutePublisher``: rows built live from the pools (a process death shows at once); a new
version only when the content changed (gauges included); an injected or random epoch; a watch
answered at once for a stale reader, woken by ``notify``, catching a death through its tick,
capped at 30 s, answered at once after ``close``; its watchers counted; and its metrics."""

from __future__ import annotations

import asyncio
import dataclasses

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.inference.engines.gauges import EngineLoad
from omnia_infer.inference.serving.metrics import RouteTableMetrics
from omnia_infer.inference.serving.publisher import RoutePublisher
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.inference.serving.routing.table.routes import RouteState
from tests.helpers import FakeWorkers
from tests.inference.serving.replicas.test_pool import CountingPlace

REF = ModelRef("m", Mode.GPU)


@dataclasses.dataclass
class Entry:
    ref: ModelRef
    pool: WorkerPool
    kind: str = "text"
    engine_name: str = "vllm"


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _pool(tmp_path, **kwargs) -> WorkerPool:
    return WorkerPool("m", 1000, tmp_path, launch_factory=lambda port, device, offload: None,
                      max_replicas=2, routing=RoutingSettings(), **kwargs)


async def _running(pool: WorkerPool, n: int = 2) -> None:
    for index in range(n):
        worker, _queue = pool._new_replica()
        worker.begin(CountingPlace(index=index), pool.load_wait_seconds)
        await worker.started()


@pytest.fixture
def fakes(monkeypatch):
    return FakeWorkers(monkeypatch)


async def test_a_row_is_live_and_shows_a_death_at_once(tmp_path, fakes):
    pool = _pool(tmp_path)
    await _running(pool)
    publisher = RoutePublisher({REF: Entry(REF, pool)}, epoch=5)
    row = publisher.routes(REF)
    assert [r.state for r in row.replicas] == [RouteState.READY, RouteState.READY]
    assert (row.model, row.mode, row.kind, row.engine, row.max_replicas) == ("m", "gpu", "text",
                                                                           "vllm", 2)
    pool.workers[0]._group.code = -9
    assert [r.key for r in publisher.routes(REF).replicas] == [pool._key(pool.workers[1])]
    assert publisher.routes(ModelRef("m", Mode.CPU)) is None


async def test_a_version_only_on_a_change_gauges_included(tmp_path, fakes):
    pool = _pool(tmp_path)
    await _running(pool, 1)
    loads = {}
    publisher = RoutePublisher({REF: Entry(REF, pool)}, loads=lambda: loads, epoch=5)
    first = publisher.current()
    assert (first.epoch, first.version) == (5, 1)
    assert publisher.current() is first
    loads[pool.workers[0].replica_id] = EngineLoad(1, 0, 0.5)
    second = publisher.current()
    assert second.version == 2 and second.models[0].replicas[0].gauges.kv_usage == 0.5
    pool.drain()
    assert publisher.current().version == 3


def test_the_epoch_is_random_unless_given():
    epochs = {RoutePublisher({}).epoch for _ in range(5)}
    assert len(epochs) > 1 and all(0 < e < 1 << 30 for e in epochs)
    assert RoutePublisher({}, epoch=7).current().epoch == 7


def test_a_version_that_would_run_out_opens_a_new_epoch(tmp_path):
    rows = {}
    publisher = RoutePublisher(rows, epoch=7)
    publisher._last = dataclasses.replace(publisher.current(), version=2 ** 32 - 2)
    rows[REF] = Entry(REF, _pool(tmp_path))
    snapshot = publisher.current()
    assert snapshot.epoch != 7 and snapshot.version == 1


async def test_a_stale_reader_is_answered_at_once(tmp_path):
    publisher = RoutePublisher({REF: Entry(REF, _pool(tmp_path))}, epoch=5)
    assert (await publisher.watch(4, 1, 30.0)).version == 1
    assert (await publisher.watch(5, 0, 30.0)).version == 1


async def test_a_watch_wakes_on_a_change(tmp_path):
    entries = {}
    publisher = RoutePublisher(entries, epoch=5)
    publisher.tick_seconds = 30.0
    known = publisher.current()
    waiting = asyncio.ensure_future(publisher.watch(5, known.version, 30.0))
    await asyncio.sleep(0.01)
    assert not waiting.done() and publisher.watchers == 1
    entries[REF] = Entry(REF, _pool(tmp_path))
    publisher.notify()
    snapshot = await asyncio.wait_for(waiting, 1.0)
    assert snapshot.version == known.version + 1 and publisher.watchers == 0


async def test_the_tick_catches_a_death_no_signal_reports(tmp_path, fakes):
    pool = _pool(tmp_path)
    await _running(pool, 1)
    publisher = RoutePublisher({REF: Entry(REF, pool)}, epoch=5)
    publisher.tick_seconds = 0.02
    known = publisher.current()
    waiting = asyncio.ensure_future(publisher.watch(5, known.version, 30.0))
    await asyncio.sleep(0.01)
    pool.workers[0]._group.code = 1
    snapshot = await asyncio.wait_for(waiting, 1.0)
    assert snapshot.models[0].replicas == ()


async def test_the_wait_is_capped_and_close_answers_at_once():
    clock = Clock()
    publisher = RoutePublisher({}, epoch=5, clock=clock)
    publisher.tick_seconds = 0.01
    known = publisher.current()
    waiting = asyncio.ensure_future(publisher.watch(5, known.version, 3600.0))
    await asyncio.sleep(0.03)
    clock.now = 29.0
    await asyncio.sleep(0.03)
    assert not waiting.done()
    clock.now = 30.0
    assert await asyncio.wait_for(waiting, 1.0) is known
    waiting = asyncio.ensure_future(publisher.watch(5, known.version, 30.0))
    await asyncio.sleep(0.01)
    publisher.close()
    assert await asyncio.wait_for(waiting, 1.0) is known
    assert await asyncio.wait_for(publisher.watch(5, known.version, 30.0), 0.1) is known


async def test_its_metrics(tmp_path):
    registry = MetricRegistry()
    publisher = RoutePublisher({REF: Entry(REF, _pool(tmp_path))}, epoch=5)
    RouteTableMetrics(registry, publisher)
    await publisher.watch(0, 0, 0.0)
    await publisher.watch(5, 1, 0.0)
    text = registry.render()
    assert 'omnia_infer_route_table_watches_total{outcome="changed"} 1' in text
    assert 'omnia_infer_route_table_watches_total{outcome="unchanged"} 1' in text
    assert "omnia_infer_route_table_watchers 0" in text
    assert "omnia_infer_route_table_version 1" in text


async def test_watchers_woken_together_share_one_build(tmp_path, fakes, monkeypatch):
    """A supervisor's gateway workers each hold a watch (0.18): a change signal builds the table
    once for all of them, not once per watcher."""
    pool = _pool(tmp_path)
    await _running(pool)
    publisher = RoutePublisher({REF: Entry(REF, pool)}, epoch=5, clock=Clock())
    first = publisher.current()
    builds = []
    built = pool.model_routes

    def counted(*args, **kwargs):
        builds.append(True)
        return built(*args, **kwargs)

    monkeypatch.setattr(pool, "model_routes", counted)
    watches = [asyncio.ensure_future(publisher.watch(5, first.version, 30)) for _ in range(8)]
    await asyncio.sleep(0)
    assert len(builds) == 1  # one build for the eight watches' first look
    await pool.workers[0].unload("gone")
    publisher.notify()
    answered = await asyncio.gather(*watches)
    assert {a.version for a in answered} == {first.version + 1}
    assert len(builds) == 2
