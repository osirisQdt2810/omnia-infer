"""``ReplicaBook``: one process per replica id, the newest generation ordered; a duplicate or
older generation is refused; ``forget`` and ``generation``."""

from __future__ import annotations

from types import SimpleNamespace

from omnia_infer.inference.agents.host import ReplicaBook
from omnia_infer.inference.agents.messages import LoadOrder
from tests.helpers import gpu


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
