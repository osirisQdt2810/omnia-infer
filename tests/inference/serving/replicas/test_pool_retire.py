"""``WorkerPool.retire`` (1.0): a replica on a draining agent's device is listed DRAINING and
never chosen, one more is started on the spare seat while fewer than ``max_replicas`` others
run, and it is unloaded once its load is 0 (never before)."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.inference.serving.routing import RouteRequest
from omnia_infer.inference.serving.routing.table.routes import RouteState
from tests.helpers import FakeWorkers, until
from tests.inference.serving.replicas.test_pool import CountingPlace

REF = ModelRef("m", Mode.GPU)


def _pool(tmp_path, replicas: int = 2) -> WorkerPool:
    return WorkerPool("m", 1000, tmp_path, launch_factory=lambda port, device, offload: None,
                      max_replicas=replicas, max_concurrency=4, routing=RoutingSettings())


async def _running(pool: WorkerPool, *indices: int) -> None:
    for index in indices:
        worker, _queue = pool._new_replica()
        worker.begin(CountingPlace(index=index), pool.load_wait_seconds)
        await worker.started()


async def test_a_retiring_replica_is_listed_draining_and_never_chosen(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool = _pool(tmp_path)
    await _running(pool, 0, 1)
    first, second = pool.workers
    first.streams = 1  # busy: kept until its stream ends
    assert pool.retire(frozenset({"nvidia:0"}), None) == 1
    assert pool.retire(frozenset({"nvidia:0"}), None) == 0  # once
    states = [r.state for r in pool.model_routes(REF).replicas]
    assert states == [RouteState.DRAINING, RouteState.READY]
    second.streams = 3  # busier than the retiring one: still never chosen
    for _ in range(3):
        worker, _queue = await pool.pick(CountingPlace(), None, RouteRequest())
        assert worker is second
    assert first.running and first.retiring


async def test_it_is_unloaded_once_its_load_is_zero(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    pool = _pool(tmp_path)
    await _running(pool, 0, 1)
    first = pool.workers[0]
    first.streams = 1
    pool.retire(frozenset({"nvidia:0"}), None)
    await asyncio.sleep(0)
    assert fakes.unloaded == [] and first.running
    first.streams = 0
    pool.retire(frozenset({"nvidia:0"}), None)
    await until(lambda: not first.running)
    assert fakes.unloaded == ["m"] and pool.workers[1].running


async def test_one_more_starts_on_the_spare_seat_while_under_max_replicas(tmp_path,
                                                                          monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    pool = _pool(tmp_path, replicas=1)
    await _running(pool, 0)
    pool.workers[0].streams = 1
    spare = CountingPlace(index=5)
    assert pool.retire(frozenset({"nvidia:0"}), spare) == 1
    await until(lambda: len(pool.workers) == 2 and pool.workers[1].running)
    assert spare.calls == 1 and fakes.launched[-1][1] == "nvidia:5"
    worker, _queue = await pool.pick(CountingPlace(), None, RouteRequest())
    assert worker is pool.workers[1]


async def test_no_spare_at_max_replicas_or_off_the_draining_devices(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool = _pool(tmp_path, replicas=2)
    await _running(pool, 0, 1)
    spare = CountingPlace(index=5)
    assert pool.retire(frozenset({"nvidia:7"}), spare) == 0
    pool.workers[0].streams = pool.workers[1].streams = 1
    assert pool.retire(frozenset({"nvidia:0"}), spare) == 1  # one other runs: 1 < 2
    await until(lambda: spare.calls == 1)
    assert pool.retire(frozenset({"nvidia:0", "nvidia:1"}), spare) == 1
    await until(lambda: spare.calls == 2)  # only the first spare serves: one more
    pool.workers[2].streams = pool.workers[3].streams = 1
    assert pool.retire(frozenset({"nvidia:0", "nvidia:1", "nvidia:9"}), spare) == 0
    await asyncio.sleep(0)
    assert spare.calls == 2 and len(pool.workers) == 4  # two serve: at max_replicas


async def test_every_replica_retiring_a_request_waits_for_the_spare(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    pool = _pool(tmp_path, replicas=1)
    await _running(pool, 0)
    fakes.hold(fakes.ready, "m")
    pool.workers[0].streams = 1
    pool.retire(frozenset({"nvidia:0"}), CountingPlace(index=5))
    picking = asyncio.ensure_future(pool.pick(CountingPlace(index=6), None, RouteRequest()))
    await asyncio.sleep(0.05)
    assert not picking.done()
    fakes.ready["m"].set()
    worker, _queue = await picking
    assert worker is pool.workers[1] and worker.device.id == "nvidia:5"


async def test_a_replica_still_starting_on_a_draining_device_retires_and_is_not_joined(
        tmp_path, monkeypatch):
    """Review: a start accepted before the drain is retired too: a request does not join it
    (it is started elsewhere), and it is never unloaded while it starts."""
    fakes = FakeWorkers(monkeypatch)
    pool = _pool(tmp_path)
    fakes.hold(fakes.ready, "m")
    first, _queue = pool._new_replica()
    first.begin(CountingPlace(index=0), pool.load_wait_seconds)
    await until(lambda: first.device is not None)
    assert pool.retire(frozenset({"nvidia:0"}), None) == 1 and first.retiring
    await asyncio.sleep(0)
    assert fakes.unloaded == []  # starting: not unloaded
    picking = asyncio.ensure_future(pool.pick(CountingPlace(index=4), None, RouteRequest()))
    await until(lambda: len(pool.workers) == 2)
    fakes.ready["m"].set()
    worker, _queue = await picking
    assert worker is pool.workers[1] and worker.device.id == "nvidia:4"


async def test_a_request_waiting_on_a_start_that_retires_meanwhile_is_admitted_elsewhere(
        tmp_path, monkeypatch):
    """Review: a request joined a start accepted before the drain; the replica retires while
    it waits, so once the start ends the request is not admitted to it."""
    fakes = FakeWorkers(monkeypatch)
    pool = _pool(tmp_path)
    fakes.hold(fakes.ready, "m")
    picking = asyncio.ensure_future(pool.pick(CountingPlace(index=0), None, RouteRequest()))
    await until(lambda: pool.workers and pool.workers[0].device is not None)
    first = pool.workers[0]
    assert pool.retire(frozenset({"nvidia:0"}), None) == 1
    fakes.ready["m"].set()
    worker, _queue = await picking
    assert worker is not first and first.retiring and not worker.retiring


async def test_a_stand_in_that_finds_no_seat_leaves_its_waiters_to_a_plain_placement(
        tmp_path, monkeypatch):
    """Review: a request that joined a retiring replica's stand-in is placed plainly when the
    stand-in's best-effort seat fails, not refused."""
    from omnia_infer.core.errors import Busy

    fakes = FakeWorkers(monkeypatch)
    pool = _pool(tmp_path, replicas=1)
    await _running(pool, 0)
    pool.workers[0].streams = 1
    pool.retire(frozenset({"nvidia:0"}), CountingPlace(error=Busy("no free GPU")))
    assert pool.workers[1].starting  # the stand-in: a request joins it
    worker, _queue = await pool.pick(CountingPlace(index=6), None, RouteRequest())
    assert worker.device.id == "nvidia:6" and worker is pool.workers[1]
    assert fakes.launched[-1][1] == "nvidia:6"


async def test_every_waiter_on_a_stand_in_with_no_seat_joins_the_one_plain_placement(
        tmp_path, monkeypatch):
    """Review: two requests joined the stand-in; when its seat fails, both are placed plainly
    on one start (the second joins the first's), neither refused."""
    from omnia_infer.core.errors import Busy

    fakes = FakeWorkers(monkeypatch)
    pool = _pool(tmp_path, replicas=1)
    await _running(pool, 0)
    pool.workers[0].streams = 1
    hold = asyncio.Event()

    class HeldBusy(CountingPlace):
        async def __call__(self):
            await hold.wait()
            return await super().__call__()

    pool.retire(frozenset({"nvidia:0"}), HeldBusy(error=Busy("no free GPU")))
    first = asyncio.ensure_future(pool.pick(CountingPlace(index=6), None, RouteRequest()))
    second = asyncio.ensure_future(pool.pick(CountingPlace(index=7), None, RouteRequest()))
    await until(lambda: pool._queues[1].awaiting_start == 2)
    hold.set()
    (one, _q1), (two, _q2) = await asyncio.gather(first, second)
    assert one is two is pool.workers[1] and one.device.id == "nvidia:6"
    assert [device for _model, device, *_rest in fakes.launched[1:]] == ["nvidia:6"]


async def test_a_waiter_placed_plainly_keeps_its_first_deadline(tmp_path, monkeypatch):
    """Review: the plain placement after a stand-in's failed seat waits only what is left of
    the request's own wait, never a fresh one."""
    from omnia_infer.core.errors import Busy

    FakeWorkers(monkeypatch)
    pool = _pool(tmp_path, replicas=1)
    await _running(pool, 0)
    pool.workers[0].streams = 1
    pool.retire(frozenset({"nvidia:0"}), CountingPlace(error=Busy("no free GPU")))
    waits: list[float] = []
    real = pool._queues[1].wait_for_start

    async def wait_for_start(started, timeout, **kwargs):
        waits.append(timeout)
        return await real(started, timeout, **kwargs)

    monkeypatch.setattr(pool._queues[1], "wait_for_start", wait_for_start)
    loop = asyncio.get_running_loop()
    await pool._choose(CountingPlace(index=6), None, RouteRequest(), None,
                       loop.time() + 7.0)
    assert len(waits) == 2 and all(wait <= 7.0 for wait in waits) and waits[1] <= waits[0]


async def test_a_waiter_refused_while_the_stand_in_still_starts_is_refused_not_placed_again(
        tmp_path, monkeypatch):
    """Review: a queue refusal (or the waiter's own timeout) while the stand-in's start is
    still pending is the request's answer: never a plain placement, never a recursion."""
    from omnia_infer.inference.serving.replicas.request_queue import QueueFull

    FakeWorkers(monkeypatch)
    pool = _pool(tmp_path, replicas=1)
    await _running(pool, 0)
    pool.workers[0].streams = 1
    hold = asyncio.Event()

    class Held(CountingPlace):
        async def __call__(self):
            await hold.wait()
            return await super().__call__()

    pool.retire(frozenset({"nvidia:0"}), Held(index=5))

    async def full(started, timeout, **kwargs):
        started.close()  # never awaited: the waiting room is full
        raise QueueFull("the queue is full")

    monkeypatch.setattr(pool._queues[1], "wait_for_start", full)
    plain = CountingPlace(index=6)
    with pytest.raises(QueueFull):
        await pool.pick(plain, None, RouteRequest())
    assert plain.calls == 0 and pool.workers[1].starting
    hold.set()
    await pool.workers[1].started()
