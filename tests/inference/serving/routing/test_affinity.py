"""``PrefixIndex``, ``SessionTable``, ``AffinityMemory``: what the router remembers of where it
sent requests, bounded, and forgotten for a replica run that is gone."""

from __future__ import annotations

from omnia_infer.inference.serving.routing.affinity import (
    AffinityMemory,
    PrefixIndex,
    SessionTable,
)
from omnia_infer.inference.serving.routing.request import RouteRequest


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class TestPrefixIndex:
    def test_only_a_leading_run_without_a_gap_counts(self):
        index = PrefixIndex()
        index.add("a", [1, 2, 3])
        assert index.run("a", [1, 2, 3, 4]) == 3
        assert index.run("a", [1, 9, 3]) == 1
        assert index.run("a", [9, 2, 3]) == 0
        assert index.run("b", [1]) == 0

    def test_past_its_capacity_the_least_recently_used_go_first(self, monkeypatch):
        monkeypatch.setattr(PrefixIndex, "capacity", 4)
        index = PrefixIndex()
        index.add("a", [1, 2])
        index.add("a", [3, 4])
        index.add("a", [1])  # touched: 2 is now the oldest
        index.add("a", [5])
        assert index.run("a", [1]) == 1 and index.run("a", [2]) == 0
        assert index.run("a", [3]) == index.run("a", [4]) == index.run("a", [5]) == 1

    def test_a_prompts_leading_chunks_are_the_last_forgotten(self, monkeypatch):
        monkeypatch.setattr(PrefixIndex, "capacity", 3)
        index = PrefixIndex()
        index.add("a", [1, 2, 3, 4])
        assert index.run("a", [1, 2, 3, 4]) == 3

    def test_each_replica_run_has_its_own_capacity(self, monkeypatch):
        monkeypatch.setattr(PrefixIndex, "capacity", 2)
        index = PrefixIndex()
        index.add("a", [1, 2])
        index.add("b", [3, 4])
        assert index.run("a", [1, 2]) == 2 and index.run("b", [3, 4]) == 2

    def test_retain_forgets_every_other_run(self):
        index = PrefixIndex()
        index.add("a", [1])
        index.add("b", [1])
        index.retain({"b"})
        assert index.run("a", [1]) == 0 and index.run("b", [1]) == 1


class TestSessionTable:
    def test_a_session_is_remembered_until_it_expires(self):
        clock = Clock()
        table = SessionTable(clock)
        table.put("s", "a")
        clock.now += SessionTable.ttl_seconds - 1
        assert table.owner("s") == "a"
        clock.now += 1
        assert table.owner("s") is None
        assert table.owner("never") is None

    def test_put_refreshes_and_moves_it(self):
        clock = Clock()
        table = SessionTable(clock)
        table.put("s", "a")
        clock.now += 500
        table.put("s", "b")
        clock.now += 500
        assert table.owner("s") == "b"

    def test_expired_sessions_are_dropped_as_new_ones_come(self):
        clock = Clock()
        table = SessionTable(clock)
        table.put("old", "a")
        clock.now += SessionTable.ttl_seconds
        table.put("new", "a")
        assert len(table) == 1

    def test_past_its_capacity_the_oldest_go(self, monkeypatch):
        monkeypatch.setattr(SessionTable, "capacity", 2)
        table = SessionTable(Clock())
        for session in ("s1", "s2", "s3"):
            table.put(session, "a")
        assert len(table) == 2 and table.owner("s1") is None and table.owner("s3") == "a"

    def test_retain_drops_the_sessions_of_a_run_that_is_gone(self):
        table = SessionTable(Clock())
        table.put("s1", "a")
        table.put("s2", "b")
        table.retain({"a", "b", "c"})
        assert table.owner("s1") == "a" and table.owner("s2") == "b"
        table.retain({"b"})
        assert table.owner("s1") is None and table.owner("s2") == "b"
        table.put("s3", "z")
        table.retain({"b"})
        assert table.owner("s3") is None


def test_the_memory_remembers_both_and_forgets_both():
    memory = AffinityMemory()
    memory.remember(RouteRequest(chunks=(1, 2), session="s"), "a")
    memory.remember(RouteRequest(), "b")
    assert memory.prefixes.run("a", [1, 2]) == 2 and memory.sessions.owner("s") == "a"
    memory.retain(["b"])
    assert memory.prefixes.run("a", [1, 2]) == 0 and memory.sessions.owner("s") is None
