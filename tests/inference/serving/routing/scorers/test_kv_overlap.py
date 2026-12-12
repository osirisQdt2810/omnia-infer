"""``kv_overlap`` (0.19, D34): Dynamo's cost ``load + credit · (1 − held / total)``, min-max
scaled with the lowest cost first; its credit from the profile; a partial keying's total; and
abstaining whenever the route is not precise."""

from __future__ import annotations

import pytest

from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.inference.serving.routing.affinity import AffinityMemory
from omnia_infer.inference.serving.routing.base import Candidate
from omnia_infer.inference.serving.routing.request import RouteRequest
from omnia_infer.inference.serving.routing.scorers import KvOverlapScorer

BLOCKS = (11, 12, 13, 14)


def _candidates(*loads):
    return [Candidate(f"r{i}/1", load=load, waiting=0, limit=8) for i, load in enumerate(loads)]


def _memory(held: dict, size: int = 16) -> AffinityMemory:
    memory = AffinityMemory()
    for key, blocks in held.items():
        memory.kv.reset(key, size)
        if blocks:
            memory.kv.stored(key, blocks, 1)
    return memory


def _request(**fields) -> RouteRequest:
    return RouteRequest(blocks=BLOCKS, block_tokens=16, prompt_tokens=64, **fields)


def test_the_cost_is_load_plus_the_share_left_to_prefill():
    memory = _memory({"r0/1": BLOCKS, "r1/1": (), "r2/1": BLOCKS[:2]})
    scores = KvOverlapScorer().score(_request(), _candidates(1, 0, 0), memory)
    # costs: 1 + 0, 0 + 1, 0 + 0.5 -> min 0.5, max 1
    assert scores == [0.0, 0.0, 1.0]


def test_the_credit_weighs_the_prefill():
    memory = _memory({"r0/1": BLOCKS, "r1/1": ()})
    assert KvOverlapScorer(1.0).score(_request(), _candidates(1, 0), memory) == [1.0, 1.0]
    assert KvOverlapScorer(0.5).score(_request(), _candidates(1, 0), memory) == [0.0, 1.0]


def test_a_partial_keying_counts_its_estimated_whole():
    memory = _memory({"r0/1": BLOCKS, "r1/1": ()})
    partial = RouteRequest(blocks=BLOCKS, block_tokens=16, prompt_tokens=16 * 8)
    assert partial.total_blocks == 8
    # costs: 0 + 0.5, 0 + 1
    assert KvOverlapScorer().score(partial, _candidates(0, 0), memory) == [1.0, 0.0]


def test_it_is_built_with_the_profiles_credit():
    assert KvOverlapScorer.of(RoutingSettings(overlap_credit=0.25)).credit == 0.25
    assert KvOverlapScorer.of(RoutingSettings()).credit == 1.0


@pytest.mark.parametrize("request_, held, size", [
    (RouteRequest(chunks=(1,)), {"r0/1": BLOCKS, "r1/1": ()}, 16),  # no keys: approximate
    (_request(), {"r0/1": BLOCKS}, 16),  # r1 streams nothing
    (_request(), {"r0/1": BLOCKS, "r1/1": ()}, 32),  # another block size
])
def test_it_abstains_unless_the_route_is_precise(request_, held, size):
    memory = _memory(held, size)
    assert KvOverlapScorer().abstains(request_, _candidates(0, 0), memory)


def test_it_answers_a_precise_route():
    memory = _memory({"r0/1": BLOCKS, "r1/1": ()})
    assert not KvOverlapScorer().abstains(_request(), _candidates(0, 0), memory)
    assert KvOverlapScorer().score(_request(), [], memory) == []
