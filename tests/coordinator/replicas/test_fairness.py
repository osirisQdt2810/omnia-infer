"""``FairOrder`` tags requests (SFQ), serves the lowest ``(rank, start, seq)``, rolls a
withdrawn last tag back and forgets idle tenants; ``FairShare.victim`` names the place a
newcomer takes in a full room, or none."""

from __future__ import annotations

from omnia_infer.coordinator.replicas.fairness import FairOrder, FairShare, Place
from omnia_infer.core.contracts.admission.flow import Flow

A, B = Flow("a"), Flow("b")


def test_tags_follow_weight_and_the_virtual_time():
    order = FairOrder()
    a1, a2 = order.arrive(A), order.arrive(A)
    heavy = Flow("h", weight=2.0)
    h1, h2 = order.arrive(heavy), order.arrive(heavy)
    assert (a1.start, a1.finish, a2.start, a2.finish) == (0.0, 1.0, 1.0, 2.0)
    assert (h1.start, h1.finish, h2.start, h2.finish) == (0.0, 0.5, 0.5, 1.0)
    assert [order.next() for _ in range(4)] == [a1, h1, h2, a2]
    assert order.next() is None and len(order) == 0


def test_a_newcomer_starts_at_the_virtual_time_not_at_zero():
    order = FairOrder()
    for _ in range(5):
        order.arrive(A)
    for _ in range(3):
        order.next()
    late = order.arrive(B)
    assert late.start == 2.0
    assert order.next() is late or order.next() is late


def test_strict_priority_serves_a_higher_class_first():
    order = FairOrder()
    low = order.arrive(Flow("l", rank=2))
    normal = order.arrive(A)
    high = order.arrive(Flow("h", rank=0))
    assert [order.next(), order.next(), order.next()] == [high, normal, low]


def test_withdrawing_the_last_ticket_rolls_its_tag_back():
    order = FairOrder()
    first, last = order.arrive(A), order.arrive(A)
    order.withdraw(last)
    assert len(order) == 1 and order.arrive(A).start == last.start
    order.withdraw(first)
    order.withdraw(first)  # twice: nothing
    middle = order.arrive(B)
    order.arrive(B)
    order.withdraw(middle)  # not the last: no roll back
    assert order.arrive(B).start == 2.0


def test_an_idle_tenant_is_forgotten_once_the_virtual_time_passes_it():
    order = FairOrder()
    order.arrive(A)
    order.arrive(B)
    order.next()
    order.next()
    assert set(order._last_finish) == {"a", "b"}  # both finish at 1, ahead of V = 0
    order.arrive(A)
    order.arrive(A)
    order.next()
    order.next()
    assert "b" not in order._last_finish


def _places(*flows: Flow) -> list[Place]:
    return [Place(flow, seq) for seq, flow in enumerate(flows)]


def test_a_lower_class_is_displaced_first_most_held_youngest():
    low1, low2 = Flow("l1", rank=2), Flow("l2", rank=2)
    places = _places(A, low1, low2, low2, Flow("n", rank=1), low1, low2)
    victim = FairShare.victim(Flow("h", rank=0), places, 7)
    assert victim is places[6]
    assert FairShare.victim(Flow("x", rank=2), _places(Flow("h", rank=0)), 1) is None


def test_the_tenant_most_over_its_share_loses_its_youngest_place():
    places = _places(A, A, A, B, A, B)
    assert FairShare.victim(Flow("c"), places, 6) is places[4]


def test_no_victim_when_the_newcomer_is_at_its_share_or_nobody_is_over():
    places = _places(A, A, B, B)
    assert FairShare.victim(A, places, 4) is None   # never its own tenant's place
    assert FairShare.victim(Flow("c"), _places(A, B, Flow("c"), Flow("d")), 4) is None
    heavy = Flow("c", weight=3.0)
    assert FairShare.victim(heavy, _places(A, A, A, B), 4) is not None


def test_weights_shape_the_share():
    places = _places(*([Flow("a", 3.0)] * 3), B)
    assert FairShare.victim(Flow("c"), places, 4) is None


def test_a_tenant_never_displaces_its_own_lower_class_places():
    """Its priority raised live, a tenant's queued places keep their old class; its new
    request takes no place of its own (CodeRabbit, #58)."""
    old = Flow("t", rank=2)
    assert FairShare.victim(Flow("t", rank=0), _places(old, old), 2) is None
    places = _places(old, Flow("u", rank=2))
    assert FairShare.victim(Flow("t", rank=0), places, 2) is places[1]
