"""``ReplicaBook``: one process per replica id, the newest generation ordered; a duplicate or
older generation is refused; ``forget`` and ``generation``. ``PlacedReplica``: one order's run."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from omnia_infer.agent.host import PlacedReplica, ReplicaBook
from omnia_infer.core.contracts.agent.messages import LoadOrder
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from tests.fakes.runs import FakeHost
from tests.helpers import gpu, until


def _book():
    made = []

    def make(order, launch):
        made.append((order.replica_id, order.generation))
        return SimpleNamespace(replica_id=order.replica_id, launch=launch)

    return ReplicaBook(make), made


def _order(replica_id="m#1", generation=1):
    return LoadOrder(replica_id, gpu(0), generation=generation)


def test_adopt_makes_one_process_per_order():
    book, made = _book()
    assert book.adopt(_order(), "launch")
    assert made == [("m#1", 1)] and book.process("m#1").launch == "launch"
    assert book.generation("m#1") == 1 and len(book.processes()) == 1


def test_a_duplicate_or_older_generation_is_refused():
    book, made = _book()
    book.adopt(_order(generation=3), None)
    assert not book.adopt(_order(generation=3), None)
    assert not book.adopt(_order(generation=2), None)
    assert made == [("m#1", 3)]


def test_a_newer_generation_replaces_the_process():
    book, made = _book()
    book.adopt(_order(generation=1), "old")
    assert book.adopt(_order(generation=2), "new")
    assert book.process("m#1").launch == "new" and len(book.processes()) == 1


def test_forget_and_an_unknown_id():
    book, _made = _book()
    book.adopt(_order("a#1"), None)
    book.adopt(_order("b#2"), None)
    book.forget("a#1")
    book.forget("nobody")
    assert [p.replica_id for p in book.processes()] == ["b#2"]
    assert book.generation("a#1") == 0 and book.process("a#1") is None



def test_a_new_epoch_never_makes_an_order_a_duplicate():
    book, made = _book()
    assert book.adopt(_order(generation=2), "launch")
    assert not book.adopt(_order(generation=1), "launch"), "an older generation of this epoch"
    book.renew()
    assert book.adopt(_order(generation=1), "launch"), "another coordinator counts from 1"
    assert not book.adopt(_order(generation=1), "launch")
    assert made == [("m#1", 2), ("m#1", 1)] and book.generation("m#1") == 1


class TestAPlacedReplica:
    def _placed(self):
        return PlacedReplica(LoadOrder("m#1", gpu(0), model="m", generation=3, port=4100),
                             WorkerLaunch(("engine",)))

    async def test_it_is_loaded_as_ordered_and_says_launched_before_it_serves(self):
        host, placed, launched = FakeHost(), self._placed(), []
        host.hold("m")
        loading = asyncio.ensure_future(placed.load(
            host, gpu(0), offload=0.5, launched=lambda: launched.append(placed.running)))
        await until(lambda: launched)
        assert launched == [True] and placed.loading and placed.device == gpu(0)
        host.ready["m"].set()
        await loading
        [order] = host.orders
        assert (order.generation, order.port) == (3, 4100)
        assert placed.running and not placed.loading and placed.offload == 0.5

    async def test_a_start_that_fails_or_is_given_up_leaves_nothing(self):
        host, placed = FakeHost(), self._placed()
        host.hold("m")
        loading = asyncio.ensure_future(placed.load(host, gpu(0)))
        await until(lambda: placed.running)
        loading.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loading
        assert host.stopped == ["m"] and not placed.running and placed.device is None

    async def test_an_unload_asked_for_twice_waits_for_the_one_end(self):
        host, placed = FakeHost(), self._placed()
        await placed.load(host, gpu(0))
        await asyncio.gather(placed.unload("idle"), placed.unload("the agent is stopping"))
        assert host.stopped == ["m"] and placed.pid == 0
