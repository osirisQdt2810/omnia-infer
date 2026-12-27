"""``WorkerPool.admitted``: a request's replica chosen and its slot held for the context's life,
the step a gateway worker's request is admitted through (0.18); ``forward`` is that step plus
the send, and answers as it did before the split."""

from __future__ import annotations

import pytest

from omnia_infer.inference.agents.node import AgentLost
from omnia_infer.inference.serving.replicas.fairness import Flow
from omnia_infer.inference.serving.replicas.pool import Admission, Unsent, WorkerPool
from omnia_infer.inference.serving.routing.request import RouteRequest
from tests.helpers import FakeWorkers
from tests.inference.serving.replicas.test_pool import CountingPlace


def _pool(tmp_path, **kwargs) -> WorkerPool:
    return WorkerPool("m", 1000, tmp_path, launch_factory=lambda port, device, offload: None,
                      max_concurrency=2, **kwargs)


async def test_the_slot_is_held_while_the_context_lasts(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool = _pool(tmp_path)
    changed = []
    pool.watch(lambda: changed.append(True))
    async with pool.admitted(CountingPlace(), None, RouteRequest()) as admission:
        assert isinstance(admission, Admission)
        assert admission.worker is pool.workers[0] and admission.worker.running
        assert admission.queue is pool._queues[0] and pool.in_flight() == 1
        assert admission.slot is None  # a FIFO room keeps no slot object
        assert admission.predicted is None and admission.resend_unsent is False
    assert pool.in_flight() == 0
    assert changed == []  # the caller tells the pool, once the request is over


async def test_a_fair_room_hands_the_slot_over(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool = _pool(tmp_path, fair_queues=True)
    async with pool.admitted(CountingPlace(), None, None, Flow("team-a")) as admission:
        assert admission.slot is not None
        admission.slot.keep()  # a stream keeps it past the context
    assert pool.in_flight() == 0 and pool._queues[0]._streams == 1
    pool.workers[0].finish_stream()
    assert pool._queues[0]._streams == 0


async def test_forward_is_admitted_then_sent(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool = _pool(tmp_path)
    response, worker = await pool.forward(CountingPlace(), "POST", "/x", b"{}", {})
    assert response == "m on nvidia:0" and worker is pool.workers[0]
    assert pool.in_flight() == 0


async def test_a_replica_ended_while_waiting_is_unsent_only_where_resent(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool = _pool(tmp_path, resend_unsent=True)
    await pool.forward(CountingPlace(), "POST", "/x", b"{}", {})
    pool.workers[0]._group = None  # it ended: the pool starts it again, then it has ended
    original = pool._choose

    async def ended(*args):
        worker, queue, predicted = await original(*args)
        worker._group = None
        return worker, queue, predicted

    monkeypatch.setattr(pool, "_choose", ended)
    with pytest.raises(Unsent, match="ended while the request waited"):
        async with pool.admitted(CountingPlace(), None, None):
            pass
    assert pool.in_flight() == 0


async def test_a_lost_agent_is_unsent_with_resend_and_raised_without(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)

    async def lost(*args):
        raise AgentLost("gpu-0 was lost")

    for resend, raised in ((True, Unsent), (False, AgentLost)):
        pool = _pool(tmp_path, resend_unsent=resend)
        monkeypatch.setattr(pool, "_choose", lost)
        with pytest.raises(raised, match="gpu-0 was lost"):
            async with pool.admitted(CountingPlace(), None, None):
                pass
