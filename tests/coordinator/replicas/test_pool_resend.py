"""``ReplicaPool(resend_unsent=True)`` (agent processes): a request that never reached an engine
is sent again until ``load_wait_seconds``: its start lost with its agent, its replica ended
while it waited for a slot, or its connection refused. Never once sending began; and without
the flag, 0.12's behaviour."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from omnia_infer.coordinator.admission import PoolAdmission
from omnia_infer.coordinator.replicas.pool import ReplicaPool
from omnia_infer.core.contracts.admission.refusals import LoadTimeout
from omnia_infer.core.contracts.agent.node import AgentLost
from omnia_infer.gateway.pipeline.forwarding.sender import NotDelivered, ReplicaSender
from omnia_infer.gateway.pipeline.stages.dispatch import Dispatch
from tests.fakes.asking import to_pool
from tests.fakes.runs import SeatByHand
from tests.helpers import FakeRuns, gpu, until


class Place:
    """Hands out ``nvidia:0`` once its scripted errors are used up."""

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0

    async def __call__(self):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return SeatByHand(gpu(0))


def _pool(tmp_path, resend=True, **kwargs):
    return ReplicaPool("m", 1000, launch_factory=lambda port, device, offload: None,
                       resend_unsent=resend, **kwargs)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(PoolAdmission, "resend_pause_seconds", 0.01)
    monkeypatch.setattr(Dispatch, "resend_pause_seconds", 0.01)


def _refusing_once(monkeypatch, error):
    fake_send = ReplicaSender.send
    calls = []

    async def send(*args):
        calls.append(1)
        if len(calls) == 1:
            raise error
        return await fake_send(*args)

    monkeypatch.setattr(ReplicaSender, "send", send)
    return calls


async def test_a_start_lost_with_its_agent_is_sent_again(tmp_path, monkeypatch):
    FakeRuns(monkeypatch)
    place = Place(AgentLost("nvidia-0 exited"))
    response, _replica = await to_pool(_pool(tmp_path), place, "POST", "/x", b"", {})
    assert response == "m on nvidia:0" and place.calls == 2


@pytest.mark.parametrize("unreachable", [True, False])
async def test_a_request_not_delivered_is_sent_again(tmp_path, monkeypatch, unreachable):
    FakeRuns(monkeypatch)
    calls = _refusing_once(monkeypatch, NotDelivered("refused", unreachable=unreachable))
    response, _replica = await to_pool(_pool(tmp_path), Place(), "POST", "/x", b"", {})
    assert response == "m on nvidia:0" and len(calls) == 2


async def test_a_replica_that_ended_while_a_request_waited_for_its_slot(tmp_path, monkeypatch):
    fakes = FakeRuns(monkeypatch)
    fakes.hold(fakes.reply, "m")
    pool, place = _pool(tmp_path, max_concurrency=1), Place()
    first = asyncio.ensure_future(to_pool(pool, place, "POST", "/x", b"", {}))
    await until(lambda: pool.in_flight() == 1)
    second = asyncio.ensure_future(to_pool(pool, place, "POST", "/x", b"", {}))
    await until(lambda: pool.waiting() == 1)
    pool.replicas[0]._run.code = -1  # its agent was lost
    fakes.reply["m"].set()
    assert (await first)[0] == "m on nvidia:0", "it had started: it finishes"
    assert (await asyncio.wait_for(second, 2.0))[0] == "m on nvidia:0"
    assert fakes.models_launched() == ["m", "m"] and place.calls == 2


@pytest.mark.parametrize("resend", [True, False])
async def test_a_request_that_waited_waits_for_a_run_that_is_still_loading(tmp_path, monkeypatch,
                                                                          resend):
    """Its replica is started again before the slot comes free, and the new run answers nobody yet.
    The request was never sent: so it waits without the flag, too."""
    fakes = FakeRuns(monkeypatch)
    fakes.hold(fakes.reply, "m")
    pool, place = _pool(tmp_path, resend, max_concurrency=1), Place()
    first = asyncio.ensure_future(to_pool(pool, place, "POST", "/x", b"", {}))
    await until(lambda: pool.in_flight() == 1)
    second = asyncio.ensure_future(to_pool(pool, place, "POST", "/x", b"", {}))
    await until(lambda: pool.waiting() == 1)
    [replica] = pool.replicas
    replica._run.code = -1  # its agent was lost, or it crashed
    fakes.hold(fakes.ready, "m")
    assert pool.revive(place) == 1
    await until(lambda: len(fakes.launched) == 2)
    assert replica.running and replica.loading
    fakes.reply["m"].set()
    assert (await first)[0] == "m on nvidia:0"
    answered, _waiting = await asyncio.wait({second}, timeout=0.05)
    assert not answered, "sent to an engine that was still loading"
    fakes.ready["m"].set()
    assert (await asyncio.wait_for(second, 2.0))[0] == "m on nvidia:0"
    assert fakes.models_launched() == ["m", "m"] and place.calls == 2


async def test_a_failure_after_sending_began_is_never_sent_again(tmp_path, monkeypatch):
    FakeRuns(monkeypatch)
    calls = _refusing_once(monkeypatch, httpx.ReadError("reset mid-reply"))
    with pytest.raises(httpx.ReadError):
        await to_pool(_pool(tmp_path), Place(), "POST", "/x", b"", {})
    assert len(calls) == 1


async def test_past_the_load_wait_it_is_model_not_ready(tmp_path, monkeypatch):
    FakeRuns(monkeypatch)
    pool = _pool(tmp_path)
    pool.load_wait_seconds = 0.2
    place = Place(*[AgentLost("gone")] * 1000)
    with pytest.raises(LoadTimeout, match="could not take the request"):
        await to_pool(pool, place, "POST", "/x", b"", {})
    assert place.calls > 1


async def test_without_the_flag_nothing_is_sent_again(tmp_path, monkeypatch):
    FakeRuns(monkeypatch)
    with pytest.raises(AgentLost):
        await to_pool(_pool(tmp_path, resend=False), Place(AgentLost("gone")), "POST", "/x",
                                                    b"", {})
    calls = _refusing_once(monkeypatch, NotDelivered("refused"))
    with pytest.raises(NotDelivered):
        await to_pool(_pool(tmp_path, resend=False), Place(), "POST", "/x", b"", {})
    assert len(calls) == 1
