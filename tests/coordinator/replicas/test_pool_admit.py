"""``ReplicaPool.admit``: a request's replica chosen and a slot taken there, held until its grant is
settled; what the grant says of it, and how it settles the ends a send can have."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.coordinator.replicas.pool import ReplicaPool, Unsent
from omnia_infer.core.contracts.admission.flow import Flow
from omnia_infer.core.contracts.admission.grant import Outcome
from omnia_infer.core.contracts.agent.node import AgentLost
from omnia_infer.router.request import RouteRequest
from tests.coordinator.replicas.test_pool import CountingPlace
from tests.fakes.asking import to_pool
from tests.fakes.runs import serves
from tests.helpers import FakeRuns


def _pool(tmp_path, **kwargs) -> ReplicaPool:
    return ReplicaPool("m", 1000, launch_factory=lambda port, device, offload: None,
                      max_concurrency=2, **kwargs)


async def test_the_slot_is_held_until_the_grant_is_settled(tmp_path, monkeypatch):
    FakeRuns(monkeypatch)
    pool = _pool(tmp_path)
    changed = []
    pool.watch(lambda: changed.append(True))
    grant = await pool.admit(CountingPlace(), None, RouteRequest())
    [replica] = pool.replicas
    assert grant.replica is replica and replica.running
    assert grant.key == f"{replica.replica_id}/1" and grant.target == replica.target
    assert grant.predicted_tokens is None and grant.resend_unsent is False
    assert pool.in_flight() == 1 and changed == []
    grant.settle(Outcome.DONE)
    assert pool.in_flight() == 0 and changed == [True]


@pytest.mark.parametrize("fair, held", [(True, 1), (False, 0)])
async def test_a_stream_counts_until_it_ends(tmp_path, monkeypatch, fair, held):
    """In a fair room it holds its slot, too."""
    FakeRuns(monkeypatch)
    pool = _pool(tmp_path, fair_queues=fair)
    grant = await pool.admit(CountingPlace(), None, None, Flow("team-a") if fair else None)
    grant.settle(Outcome.STREAMING)
    [replica], [room] = pool.replicas, pool._queues
    assert (pool.in_flight(), replica.streams, room._streams) == (0, 1, held)
    assert room._free == 2 - held
    grant.stream_ended()
    grant.stream_ended()
    assert (replica.streams, room._streams, room._free) == (0, 0, 2)


@pytest.mark.parametrize("fair, held", [(True, 1), (False, 0)])
async def test_a_stream_that_ends_twice_ends_no_other(tmp_path, monkeypatch, fair, held):
    """As ``Grant`` promises: the second time, nothing."""
    FakeRuns(monkeypatch)
    pool = _pool(tmp_path, fair_queues=fair)
    grants = [await pool.admit(CountingPlace(), None, None, Flow("team-a") if fair else None)
              for _stream in range(2)]
    for grant in grants:
        grant.settle(Outcome.STREAMING)
    grants[0].stream_ended()
    grants[0].stream_ended()
    [replica], [room] = pool.replicas, pool._queues
    assert (replica.streams, room._streams, room._free) == (1, held, 2 - held)


@pytest.mark.parametrize("outcome", [Outcome.DONE, Outcome.STREAMING, Outcome.FAILED])
async def test_a_replica_is_idle_from_the_end_of_a_request_not_its_start(tmp_path, monkeypatch,
                                                                        outcome):
    """Else one long answer would have it unloaded for idling the moment it is given."""
    FakeRuns(monkeypatch)
    pool = _pool(tmp_path)
    grant = await pool.admit(CountingPlace(), None, None)
    [replica] = pool.replicas
    replica._last_used -= 600.0
    assert replica.idle_seconds() >= 600.0
    grant.settle(outcome)
    assert replica.idle_seconds() < 60.0


async def test_a_reply_that_is_no_stream_has_no_end_to_tell(tmp_path, monkeypatch):
    FakeRuns(monkeypatch)
    pool = _pool(tmp_path)
    streaming = await pool.admit(CountingPlace(), None, None)
    streaming.settle(Outcome.STREAMING)
    whole = await pool.admit(CountingPlace(), None, None)
    whole.settle(Outcome.DONE)
    whole.stream_ended()
    assert pool.replicas[0].streams == 1


class Door:
    """A node's proxy, as its replica reaches it."""

    base_url, client, headers = "https://gpu-b.example:8724", None, {}

    def __init__(self):
        self.told = []

    def reached(self):
        self.told.append("reached")

    def unreachable(self):
        self.told.append("unreachable")


@pytest.mark.parametrize("outcome, told", [
    (Outcome.DONE, ["reached"]), (Outcome.STREAMING, ["reached"]), (Outcome.UNSENT, ["reached"]),
    (Outcome.UNREACHABLE, ["unreachable"]), (Outcome.FAILED, [])])
async def test_a_nodes_proxy_is_counted_reached_or_not(tmp_path, monkeypatch, outcome, told):
    FakeRuns(monkeypatch)
    pool, door = _pool(tmp_path), Door()
    await to_pool(pool, CountingPlace(), "POST", "/x", b"", {})
    pool.replicas[0]._run.target = door
    grant = await pool.admit(CountingPlace(), None, None)
    assert grant.target.proxied and grant.target.base_url == door.base_url
    grant.settle(outcome)
    assert door.told == told and pool.in_flight() == 0


async def test_a_late_failure_counts_against_the_node_the_request_went_to(tmp_path, monkeypatch):
    """A connection to a dead node times out after seconds: by then the replica may run on another
    node, which three of these would have declared lost."""
    FakeRuns(monkeypatch)
    pool, dead, healthy = _pool(tmp_path), Door(), Door()
    await to_pool(pool, CountingPlace(), "POST", "/x", b"", {})
    [replica] = pool.replicas
    replica._run.target = dead
    late = await pool.admit(CountingPlace(), None, None)
    serves(replica, 4200).target = healthy
    late.settle(Outcome.UNREACHABLE)
    assert (dead.told, healthy.told) == (["unreachable"], [])


@pytest.mark.parametrize("resend, next_run, raised", [
    (True, "none", Unsent), (False, "none", ConnectionError),
    (True, "loading", Unsent), (False, "loading", Unsent)])
async def test_a_replica_ended_while_waiting_gets_nothing(tmp_path, monkeypatch, resend, next_run,
                                                          raised):
    """Neither its old port, which another listener may own by now, nor the run that is loading in
    its place: that one is waited for. Where none is, a place is asked for again only where requests
    are sent again."""
    FakeRuns(monkeypatch)
    pool = _pool(tmp_path, resend_unsent=resend)
    await to_pool(pool, CountingPlace(), "POST", "/x", b"{}", {})
    pool.replicas[0]._run = None  # it ended: the pool starts it again, then it has ended
    original = pool._choose

    async def ended(*args):
        replica, queue, predicted = await original(*args)
        if next_run == "loading":
            replica._start = asyncio.get_running_loop().create_future()
            assert replica.running and replica.starting
        else:
            replica._run = None
        return replica, queue, predicted

    monkeypatch.setattr(pool, "_choose", ended)
    with pytest.raises(raised, match="ended while the request waited"):
        await pool.admit(CountingPlace(), None, None)
    assert pool.in_flight() == 0


async def test_a_lost_agent_is_unsent_with_resend_and_raised_without(tmp_path, monkeypatch):
    FakeRuns(monkeypatch)

    async def lost(*args):
        raise AgentLost("gpu-0 was lost")

    for resend, raised in ((True, Unsent), (False, AgentLost)):
        pool = _pool(tmp_path, resend_unsent=resend)
        monkeypatch.setattr(pool, "_choose", lost)
        with pytest.raises(raised, match="gpu-0 was lost"):
            await pool.admit(CountingPlace(), None, None)
