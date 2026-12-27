"""``Replica``: a replica's life on the host it is given: loaded once, unloaded, each start metered
by its outcome, and what it says of itself."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.agent.local.in_process import LocalAgent
from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.metrics import ServingMetrics
from omnia_infer.coordinator.placement.placement import Seat
from omnia_infer.coordinator.replicas.replica import Replica
from omnia_infer.core.contracts.admission.refusals import InsufficientMemory
from omnia_infer.core.contracts.agent.node import ReplicaStartFailed
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.telemetry import MetricRegistry
from tests.fakes.runs import FakeHost, FakeRun
from tests.helpers import gpu, until


def _replica(meter=None, argv=("engine",)):
    return Replica("m", lambda port, device, offload: WorkerLaunch((*argv, str(port))), meter)


class RunsThat(FakeHost):
    """A host whose runs' ``ready`` raises."""

    def __init__(self, error):
        super().__init__()
        self.error = error

    def start(self, order, launch):
        run = super().start(order, launch)

        async def ready():
            raise self.error

        run.ready = ready
        return run


async def test_it_runs_from_its_load_to_its_unload():
    host, replica = FakeHost(), _replica()
    assert replica.idle_seconds() == 0.0 and replica.device is None
    await replica.load(host, gpu(0), offload=0.25)
    [order] = host.orders
    assert (order.model, order.device, order.offload, order.port) == ("m", gpu(0), 0.25,
                                                                      replica.port)
    assert replica.running and replica.device == gpu(0) and replica.offload == 0.25
    await replica.load(host, gpu(1))
    assert len(host.orders) == 1, "it runs already"
    await replica.unload("idle")
    await replica.unload("again")
    assert not replica.running and replica.device is None and host.stopped == ["m"]


async def test_a_run_that_ended_by_itself_is_cleared_away_before_the_next():
    host, replica = FakeHost(), _replica()
    await replica.load(host, gpu(0))
    replica._run.code = 1
    assert replica.ended and not replica.running
    await replica.load(host, gpu(1))
    assert host.stopped == ["m"] and replica.running and replica.device == gpu(1)


async def test_a_load_waits_until_nothing_is_left_of_the_last_run():
    host, replica, left = FakeHost(), _replica(), asyncio.Event()
    await replica.load(host, gpu(0))

    async def gone(within):
        await left.wait()
        return True

    replica._run.gone = gone
    unloading = asyncio.ensure_future(replica.unload("idle"))
    await until(lambda: host.stopped)
    loading = asyncio.ensure_future(replica.load(host, gpu(0)))
    await asyncio.sleep(0.01)
    assert len(host.orders) == 1 and not unloading.done()
    left.set()
    await asyncio.gather(unloading, loading)
    assert len(host.orders) == 2 and replica.running


class TestTheLoadsItRecords:
    """``omnia_infer_loads_total`` by outcome, and the time of a successful one."""

    @staticmethod
    def _meter():
        metrics = ServingMetrics(MetricRegistry())
        return metrics, metrics.for_ref(ModelRef("m", Mode.GPU))

    @staticmethod
    def _outcomes(metrics) -> dict[str, float]:
        return {labels["outcome"]: value for labels, value in metrics.loads.samples()}

    async def test_a_healthy_start_is_ok_and_timed(self):
        metrics, meter = self._meter()
        await _replica(meter).load(FakeHost(), gpu(0))
        assert self._outcomes(metrics) == {"ok": 1}
        [count] = [v for name, _labels, v in metrics.load_seconds.series()
                   if name.endswith("_count")]
        assert count == 1

    @pytest.mark.parametrize("error, outcome", [
        (ReplicaStartFailed("exited with code 1"), "failed"),
        (InsufficientMemory("no room"), "out_of_memory")])
    async def test_a_failed_start_is_not_timed_and_leaves_nothing(self, error, outcome):
        metrics, meter = self._meter()
        host, replica = RunsThat(error), _replica(meter)
        with pytest.raises(type(error)):
            await replica.load(host, gpu(0))
        assert self._outcomes(metrics) == {outcome: 1}
        assert metrics.load_seconds.series() == []
        assert host.stopped == ["m"] and not replica.running and not replica.ended

    async def test_a_launch_that_does_not_fit_starts_nothing(self):
        metrics, meter = self._meter()

        def refuses(port, device, offload):
            raise InsufficientMemory("no room")

        host = FakeHost()
        with pytest.raises(InsufficientMemory):
            await Replica("m", refuses, meter).load(host, gpu(0))
        assert self._outcomes(metrics) == {"out_of_memory": 1} and host.orders == []

    async def test_a_cancelled_start_is_cancelled(self):
        metrics, meter = self._meter()
        host, replica = FakeHost(), _replica(meter)
        host.hold("m")
        loading = asyncio.create_task(replica.load(host, gpu(0)))
        await until(lambda: replica.loading and host.orders)
        loading.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loading
        assert self._outcomes(metrics) == {"cancelled": 1} and host.stopped == ["m"]


async def test_begin_returns_its_start():
    host, replica = FakeHost(), _replica()

    agent = LocalAgent({}, host, processes=lambda: [replica])

    async def place():
        return Seat(gpu(0), agent)

    start = replica.begin(place, 5.0)
    assert isinstance(start, asyncio.Future)
    await start
    assert replica.running


async def test_status_shows_its_port_and_its_masked_argv_while_running():
    replica = _replica(argv=("engine", "--api-key", "s3cret", "--port"))
    assert replica.status()["argv"] == ()
    await replica.load(FakeHost(), gpu(0))
    assert replica.status()["port"] == replica.port > 0
    assert replica.status()["argv"] == ("engine", "--api-key", "***", "--port", str(replica.port))
    await replica.unload("test")
    assert replica.status()["argv"] == ()


async def test_its_run_says_where_its_requests_go():
    replica = _replica()
    await replica.load(FakeHost(), gpu(0))
    assert replica.address() == (f"http://127.0.0.1:{replica.port}", False)
    assert isinstance(replica._run, FakeRun) and replica.route_headers() == {}
