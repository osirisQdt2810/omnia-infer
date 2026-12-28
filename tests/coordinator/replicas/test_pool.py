"""``ReplicaPool``: one start shared by every request waiting for it, bounded by the waiting room
and ``load_wait_seconds``; a draining pool holds new requests at its door."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.metrics import ServingMetrics
from omnia_infer.coordinator.placement.placement import EngineBusy
from omnia_infer.coordinator.replicas.pool import ReplicaPool
from omnia_infer.core.contracts.admission.refusals import LoadTimeout, QueueFull
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.telemetry import MetricRegistry
from tests.fakes.asking import to_pool
from tests.fakes.runs import FakeHost, SeatByHand
from tests.helpers import FakeRuns, gpu, until


class CountingPlace:
    """A placement that hands out ``nvidia:<index>``, or fails, counting how often it is
    asked."""

    def __init__(self, error=None, index=0):
        self.calls = 0
        self.error = error
        self.index = index

    async def __call__(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return SeatByHand(gpu(self.index))


def _pool(tmp_path, **kwargs):
    return ReplicaPool("m", 1000, launch_factory=lambda port, device, offload: None,
                      **kwargs)


async def test_requests_arriving_while_it_starts_wait_for_that_one_start(tmp_path, monkeypatch):
    fakes = FakeRuns(monkeypatch)
    fakes.hold(fakes.ready, "m")
    pool, place = _pool(tmp_path, max_concurrency=4), CountingPlace()
    requests = [asyncio.create_task(to_pool(pool, place, "POST", "/x", b"", {}))
                for _ in range(3)]
    await until(lambda: fakes.launched)
    assert all(not r.done() for r in requests)
    fakes.ready["m"].set()
    answers = await asyncio.gather(*requests)
    assert [response for response, _replica in answers] == ["m on nvidia:0"] * 3
    assert place.calls == 1 and fakes.models_launched() == ["m"]


async def test_a_failed_start_reaches_every_waiter(tmp_path, monkeypatch):
    FakeRuns(monkeypatch)
    pool, place = _pool(tmp_path), CountingPlace(error=RuntimeError("no device"))
    results = await asyncio.gather(*(to_pool(pool, place, "POST", "/x", b"", {})
                                    for _ in range(3)), return_exceptions=True)
    assert [str(r) for r in results] == ["no device"] * 3
    assert place.calls == 1


async def test_after_a_failed_start_the_next_request_starts_it_again(tmp_path, monkeypatch):
    FakeRuns(monkeypatch)
    pool, place = _pool(tmp_path), CountingPlace(error=RuntimeError("no device"))
    with pytest.raises(RuntimeError):
        await to_pool(pool, place, "POST", "/x", b"", {})
    place.error = None
    response, _replica = await to_pool(pool, place, "POST", "/x", b"", {})
    assert response == "m on nvidia:0" and place.calls == 2


async def test_beyond_the_waiting_room_a_request_is_queue_full(tmp_path, monkeypatch):
    fakes = FakeRuns(monkeypatch)
    fakes.hold(fakes.ready, "m")
    pool, place = _pool(tmp_path), CountingPlace()
    first = asyncio.create_task(to_pool(pool, place, "POST", "/x", b"", {}))
    await until(lambda: fakes.launched)
    pool._queues[0].depth = 1
    with pytest.raises(QueueFull):
        await to_pool(pool, place, "POST", "/x", b"", {})
    fakes.ready["m"].set()
    await first


async def test_a_start_slower_than_the_load_wait_is_a_load_timeout_and_goes_on(tmp_path,
                                                                                monkeypatch):
    fakes = FakeRuns(monkeypatch)
    fakes.hold(fakes.ready, "m")
    pool, place = _pool(tmp_path), CountingPlace()
    pool.load_wait_seconds = 0.05
    with pytest.raises(LoadTimeout):
        await to_pool(pool, place, "POST", "/x", b"", {})
    fakes.ready["m"].set()
    await until(lambda: pool.running() and not pool.replicas[0].starting)
    response, _replica = await to_pool(pool, place, "POST", "/x", b"", {})
    assert response == "m on nvidia:0" and place.calls == 1


async def test_no_seat_within_the_load_wait_is_a_load_timeout(tmp_path, monkeypatch):
    FakeRuns(monkeypatch)
    pool = _pool(tmp_path)
    pool.load_wait_seconds = 0.05

    async def never():
        await asyncio.Event().wait()

    with pytest.raises(LoadTimeout):
        await to_pool(pool, never, "POST", "/x", b"", {})
    await until(lambda: not pool.replicas[0].starting)


async def test_a_draining_pool_holds_a_new_request_at_its_door(tmp_path, monkeypatch):
    fakes = FakeRuns(monkeypatch)
    pool, place = _pool(tmp_path), CountingPlace()
    await to_pool(pool, place, "POST", "/x", b"", {})
    pool.drain()
    held = asyncio.create_task(to_pool(pool, place, "POST", "/x", b"", {}))
    await asyncio.sleep(0.05)
    assert not held.done() and pool.busy() == 0
    await pool.replicas[0].unload("making room")
    pool.undrain()
    response, _replica = await held
    assert response == "m on nvidia:0"
    assert fakes.models_launched() == ["m", "m"] and place.calls == 2


async def test_a_streamed_reply_keeps_it_busy_and_from_the_idle_reaper(tmp_path, monkeypatch):
    FakeRuns(monkeypatch)
    pool = _pool(tmp_path)
    changes = []
    pool.watch(lambda: changes.append("changed"))
    _response, replica = await to_pool(pool, CountingPlace(), "POST", "/x", b"", {})
    replica.streams += 1  # as send() counts a text/event-stream reply
    assert pool.busy() == 1
    assert not await pool.stop_if_idle(0)
    replica.finish_stream()
    assert pool.busy() == 0 and changes[-1] == "changed"
    assert await pool.stop_if_idle(0)


class TestTheWaitsItRecords:
    """Each wait a request goes through is observed under its stage: ``load`` on a cold
    start, ``slot`` on every request, ``door`` while the pool drains."""

    @staticmethod
    def _metered(pool) -> ServingMetrics:
        """The metrics ``pool`` records into from now on, as ``ModelManager.register`` sets."""
        metrics = ServingMetrics(MetricRegistry())
        pool.meter = metrics.for_ref(ModelRef("m", Mode.GPU))
        return metrics

    @staticmethod
    def _stages(metrics) -> dict[str, float]:
        return {dict(labels)["stage"]: value
                for name, labels, value in metrics.queue_wait.series()
                if name.endswith("_count")}

    async def test_a_cold_start_waits_for_the_load_then_every_request_for_a_slot(self, tmp_path,
                                                                                monkeypatch):
        FakeRuns(monkeypatch)
        pool, place = _pool(tmp_path), CountingPlace()
        metrics = self._metered(pool)
        await to_pool(pool, place, "POST", "/x", b"", {})
        await to_pool(pool, place, "POST", "/x", b"", {})
        assert self._stages(metrics) == {"load": 1, "slot": 2}

    async def test_a_request_held_at_the_door_records_its_wait_there(self, tmp_path,
                                                                     monkeypatch):
        FakeRuns(monkeypatch)
        pool, place = _pool(tmp_path), CountingPlace()
        metrics = self._metered(pool)
        await to_pool(pool, place, "POST", "/x", b"", {})
        pool.drain()
        held = asyncio.create_task(to_pool(pool, place, "POST", "/x", b"", {}))
        await until(lambda: pool.waiting() == 1)
        pool.undrain()
        await held
        assert self._stages(metrics) == {"load": 1, "slot": 2, "door": 1}
        assert pool.waiting() == 0


async def test_waiting_counts_requests_for_a_slot_and_for_the_start(tmp_path, monkeypatch):
    fakes = FakeRuns(monkeypatch)
    fakes.hold(fakes.ready, "m")
    pool, place = _pool(tmp_path, max_concurrency=1), CountingPlace()
    requests = [asyncio.create_task(to_pool(pool, place, "POST", "/x", b"", {}))
                for _ in range(2)]
    await until(lambda: pool.waiting() == 2)
    fakes.hold(fakes.reply, "m")
    fakes.ready["m"].set()
    await until(lambda: pool.in_flight() == 1 and pool.waiting() == 1)
    fakes.reply["m"].set()
    await asyncio.gather(*requests)
    assert pool.waiting() == 0 and pool.in_flight() == 0


class TestWhatAReplicaHolds:
    """``on_device_mib``: what its launch says it holds (vLLM's share of the card), else the
    declared need less the share it offloads."""

    async def test_its_launch_wins(self, tmp_path, monkeypatch):
        FakeRuns(monkeypatch)
        pool = ReplicaPool("m", 10000, launch_factory=lambda port, device, offload:
                          WorkerLaunch(argv=("vllm",), device_mib=21600))
        _response, replica = await to_pool(pool, CountingPlace(), "POST", "/x", b"", {})
        assert pool.on_device_mib(replica) == 21600

    async def test_else_the_need_less_its_offload(self, tmp_path, monkeypatch):
        FakeRuns(monkeypatch)
        pool = ReplicaPool("m", 10000, launch_factory=lambda port, device, offload:
                          WorkerLaunch(argv=("llama-server",)))
        _response, replica = await to_pool(pool, CountingPlace(), "POST", "/x", b"", {})
        replica.offload = 0.25
        assert pool.on_device_mib(replica) == 7500


class TestReplicas:
    """Requests go to the least-loaded running replica; once the replicas stay full for
    ``scale_out_after_seconds``, one more starts in the background through ``spare``."""

    @staticmethod
    def _scaling(tmp_path, **kwargs):
        pool = _pool(tmp_path, max_concurrency=1, max_replicas=2, **kwargs)
        pool.scale_out_after_seconds = 0.05
        return pool

    @staticmethod
    def _ask(pool, place, spare):
        return asyncio.create_task(to_pool(pool, place, "POST", "/x", b"", {}, spare=spare))

    async def test_a_request_goes_to_the_replica_with_the_least_load(self, tmp_path,
                                                                    monkeypatch):
        fakes = FakeRuns(monkeypatch)
        pool = _pool(tmp_path, max_replicas=2, max_concurrency=4)
        first, _ = pool._new_replica()
        second, _ = pool._new_replica()
        await first.load(fakes.host, gpu(0))
        await second.load(fakes.host, gpu(1))
        first.streams = 2
        assert (await to_pool(pool, CountingPlace(), "POST", "/x", b"", {}))[0] == "m on nvidia:1"
        second.streams = 3
        assert (await to_pool(pool, CountingPlace(), "POST", "/x", b"", {}))[0] == "m on nvidia:0"

    async def test_with_one_replica_allowed_spare_is_never_asked(self, tmp_path, monkeypatch):
        fakes = FakeRuns(monkeypatch)
        pool, place, spare = _pool(tmp_path, max_concurrency=1), CountingPlace(), CountingPlace()
        pool.scale_out_after_seconds = 0
        fakes.hold(fakes.reply, "m")
        requests = [self._ask(pool, place, spare) for _ in range(3)]
        await until(lambda: pool.in_flight() == 1 and pool.waiting() == 2)
        await asyncio.sleep(0.02)
        requests.append(self._ask(pool, place, spare))
        await until(lambda: pool.waiting() == 3)
        fakes.reply["m"].set()
        await asyncio.gather(*requests)
        assert spare.calls == 0 and len(pool.replicas) == 1

    async def test_full_past_the_window_starts_exactly_one_spare_in_the_background(
            self, tmp_path, monkeypatch):
        fakes = FakeRuns(monkeypatch)
        pool, place, spare = self._scaling(tmp_path), CountingPlace(), CountingPlace(index=1)
        fakes.hold(fakes.reply, "m")
        first = self._ask(pool, place, spare)
        await until(lambda: pool.in_flight() == 1)
        second = self._ask(pool, place, spare)  # full: the window opens
        await until(lambda: pool.waiting() == 1)
        assert spare.calls == 0  # full for less than the window: no spare

        await asyncio.sleep(0.08)
        fakes.hold(fakes.ready, "m")  # the spare's start is held
        third = self._ask(pool, place, spare)
        await until(lambda: spare.calls == 1 and pool.waiting() == 2)
        assert place.calls == 1 and len(pool.replicas) == 2 and pool.replicas[1].starting

        fakes.reply["m"].set()  # served by replica 0 while the spare still starts
        results = [r for r, _w in await asyncio.gather(first, second, third)]
        assert results == ["m on nvidia:0"] * 3 and pool.replicas[1].starting
        fakes.ready["m"].set()
        await until(lambda: pool.replicas[1].running and not pool.replicas[1].starting)
        assert fakes.launched[-1] == ("m", "nvidia:1", 0.0) and spare.calls == 1

    async def test_a_spare_with_no_seat_fails_no_request_and_is_tried_again(self, tmp_path,
                                                                            monkeypatch):
        fakes = FakeRuns(monkeypatch)
        pool, place = self._scaling(tmp_path), CountingPlace()
        spare = CountingPlace(error=EngineBusy("no free GPU"))
        fakes.hold(fakes.reply, "m")
        requests = [self._ask(pool, place, spare)]
        await until(lambda: pool.in_flight() == 1)
        for expected in (1, 2):
            requests.append(self._ask(pool, place, spare))  # opens the window
            await until(lambda: pool.waiting() == len(requests) - 1)
            await asyncio.sleep(0.08)
            requests.append(self._ask(pool, place, spare))  # past it: a spare is tried
            await until(lambda: pool.waiting() == len(requests) - 1)
            await until(lambda n=expected: spare.calls == n and not pool.replicas[1].starting)
            assert len(pool.replicas) <= pool.max_replicas
        fakes.reply["m"].set()
        assert all(r == "m on nvidia:0" for r, _w in await asyncio.gather(*requests))

    async def test_no_scale_out_while_it_drains(self, tmp_path, monkeypatch):
        FakeRuns(monkeypatch)
        pool, spare = self._scaling(tmp_path), CountingPlace()
        await to_pool(pool, CountingPlace(), "POST", "/x", b"", {})
        pool._saturated_since = -1e9
        pool.drain()
        pool._scale_out(spare)
        await asyncio.sleep(0.02)
        assert spare.calls == 0 and len(pool.replicas) == 1

    async def test_after_an_eviction_at_max_replicas_the_window_starts_over(self, tmp_path,
                                                                             monkeypatch):
        """Full at ``max_replicas`` keeps no old window: once a replica is evicted, a spare
        waits a whole window of its own."""
        FakeRuns(monkeypatch)
        pool, spare = self._scaling(tmp_path), CountingPlace(index=1)
        first, _ = pool._new_replica()
        second, _ = pool._new_replica()
        await first.load(FakeHost(), gpu(0))
        await second.load(FakeHost(), gpu(1))
        pool._saturated_since = -1e9  # full for long, at max_replicas
        pool._scale_out(spare)
        assert pool._saturated_since is None
        await second.unload("making room for another model")
        pool._scale_out(spare)  # full again, one replica short: the window only opens
        await asyncio.sleep(0.02)
        assert spare.calls == 0 and pool._saturated_since is not None

    async def test_a_spare_waiting_for_its_seat_is_given_up_when_it_drains(self, tmp_path,
                                                                            monkeypatch):
        """The load this pool drains for holds placement's turn until the pool is idle; a spare
        waiting for that turn would keep it busy, so draining gives the spare up at once."""
        FakeRuns(monkeypatch)
        pool = self._scaling(tmp_path)
        changes = []
        pool.watch(lambda: changes.append("changed"))
        await to_pool(pool, CountingPlace(), "POST", "/x", b"", {})
        turn = asyncio.Event()  # never set: placement's turn stays with the other load

        async def spare():
            await turn.wait()
            return SeatByHand(gpu(1))

        pool._saturated_since = -1e9
        pool._scale_out(spare)
        await until(lambda: pool.replicas[1].starting)
        assert pool.busy() == 1
        changes.clear()
        pool.drain()
        await until(lambda: not pool.replicas[1].starting)
        assert pool.busy() == 0 and changes == ["changed"]
        assert not pool.replicas[1].running and pool.replicas[0].running

    async def test_a_spare_already_launched_is_not_given_up(self, tmp_path, monkeypatch):
        fakes = FakeRuns(monkeypatch)
        pool, spare = self._scaling(tmp_path), CountingPlace(index=1)
        await to_pool(pool, CountingPlace(), "POST", "/x", b"", {})
        fakes.hold(fakes.ready, "m")  # launched, not ready yet
        pool._saturated_since = -1e9
        pool._scale_out(spare)
        await until(lambda: pool.replicas[1].running)
        pool.drain()
        await asyncio.sleep(0.02)
        assert pool.replicas[1].starting
        fakes.ready["m"].set()
        await until(lambda: not pool.replicas[1].starting)
        assert pool.replicas[1].running

    async def test_status_lists_each_replica_with_its_load_port_and_argv(self, tmp_path,
                                                                         monkeypatch):
        FakeRuns(monkeypatch)
        pool = ReplicaPool("m", 1000, launch_factory=lambda port, device, offload:
                          WorkerLaunch(argv=("serve", "--api-key", "s3cret")))
        _response, replica = await to_pool(pool, CountingPlace(), "POST", "/x", b"", {})
        replica.streams = 1
        [row] = pool.status()["replicas"]
        assert row["in_flight"] == 1 and row["port"] == replica.port
        assert row["argv"] == ("serve", "--api-key", "***")
        assert row["device"] == "nvidia:0" and row["running"]
