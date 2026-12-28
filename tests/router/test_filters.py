"""``free_slot`` and ``balanced``: each filter's rule."""

from __future__ import annotations

import pytest

from omnia_infer.router.base import Candidate
from omnia_infer.router.filters.balanced.filter import BalancedFilter
from omnia_infer.router.filters.free_slot.filter import FreeSlotFilter
from omnia_infer.router.memory.affinity import AffinityMemory
from omnia_infer.router.request import RouteRequest


def _loads(*loads, limit=4):
    return [Candidate(f"r{i}/1", load=load, waiting=max(0, load - limit), limit=limit)
            for i, load in enumerate(loads)]


def _keys(candidates):
    return [c.key for c in candidates]


def _keep(stage, candidates):
    return stage.keep(RouteRequest(), candidates, AffinityMemory())


class TestFreeSlot:
    def test_only_those_with_room_when_any_has(self):
        assert _keys(_keep(FreeSlotFilter(), _loads(4, 3, 5, 0))) == ["r1/1", "r3/1"]

    def test_all_when_none_has(self):
        assert _keys(_keep(FreeSlotFilter(), _loads(4, 6))) == ["r0/1", "r1/1"]


class TestBalanced:
    @pytest.mark.parametrize("loads, kept", [
        ((0, 4, 5), ["r0/1", "r1/1"]),             # min 0: slack 4
        ((20, 25, 26), ["r0/1", "r1/1"]),          # min 20: slack ceil(5) = 5
        ((21, 27, 28), ["r0/1", "r1/1"]),          # min 21: slack ceil(5.25) = 6
        ((3, 3), ["r0/1", "r1/1"]),
    ])
    def test_none_loaded_more_than_the_slack_above_the_least(self, loads, kept):
        assert _keys(_keep(BalancedFilter(), _loads(*loads, limit=64))) == kept

    def test_no_candidate_keeps_none(self):
        assert _keep(BalancedFilter(), []) == []
