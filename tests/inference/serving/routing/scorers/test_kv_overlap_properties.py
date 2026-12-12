"""``kv_overlap``'s properties over seeded random candidates and indexes (500 cases each): more
blocks held never lowers a replica's score and more load never raises it; as the credit nears
0 the order is the load order; and when it abstains the router's totals and choice are
bit-identical to the same profile without it (the oracle: approximate pools, llama.cpp and
desktops decide exactly as 0.18)."""

from __future__ import annotations

import dataclasses
import random

from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.inference.serving.routing import Candidate, Router, RouteRequest
from omnia_infer.inference.serving.routing.affinity import AffinityMemory
from omnia_infer.inference.serving.routing.scorers import KvOverlapScorer

CASES = 500


def _case(rng: random.Random):
    n = rng.randint(2, 5)
    blocks = tuple(rng.randrange(1 << 60) for _ in range(rng.randint(1, 12)))
    memory = AffinityMemory()
    candidates = []
    for i in range(n):
        key = f"r{i}/1"
        memory.kv.reset(key, 16)
        held = rng.randint(0, len(blocks))
        if held:
            memory.kv.stored(key, blocks[:held], rng.choice([1, 1, 2]))
        candidates.append(Candidate(key, load=rng.randint(0, 8), waiting=0, limit=8))
    extra = rng.choice([0, 0, rng.randint(1, 20)])
    request = RouteRequest(blocks=blocks, block_tokens=16,
                           prompt_tokens=16 * (len(blocks) + extra))
    return request, candidates, memory


def test_more_held_never_lowers_and_more_load_never_raises():
    rng = random.Random("kv-overlap-monotone")
    for _ in range(CASES):
        request, candidates, memory = _case(rng)
        scorer = KvOverlapScorer(rng.choice([0.25, 0.5, 1.0]))
        before = scorer.score(request, candidates, memory)
        target = rng.randrange(len(candidates))
        memory.kv.stored(candidates[target].key, request.blocks, 1)
        after_hold = scorer.score(request, candidates, memory)
        assert after_hold[target] >= before[target] - 1e-12
        busier = list(candidates)
        busier[target] = dataclasses.replace(busier[target], load=busier[target].load + 1)
        after_load = scorer.score(request, busier, memory)
        assert after_load[target] <= after_hold[target] + 1e-12


def test_a_tiny_credit_orders_by_load():
    rng = random.Random("kv-overlap-credit")
    for _ in range(CASES):
        request, candidates, memory = _case(rng)
        scores = KvOverlapScorer(1e-9).score(request, candidates, memory)
        for a, b in zip(candidates, candidates[1:], strict=False):
            i, j = candidates.index(a), candidates.index(b)
            if a.load < b.load:
                assert scores[i] > scores[j]
            elif a.load > b.load:
                assert scores[i] < scores[j]


def test_abstaining_totals_exactly_as_without_it():
    rng = random.Random("kv-overlap-oracle")
    base = RoutingSettings()
    with_it = dataclasses.replace(base, scorers=base.scorers + (("kv_overlap", 2.0),))
    for _ in range(CASES):
        request, candidates, memory = _case(rng)
        mode = rng.choice(["approximate", "not_live", "other_size"])
        if mode == "approximate":
            request = RouteRequest(chunks=tuple(rng.randrange(1 << 60) for _ in range(3)))
        elif mode == "not_live":
            memory.kv.retain(set())  # no stream: whatever the filters keep
        else:
            for candidate in candidates:  # every stream at another block size
                memory.kv.reset(candidate.key, 32)
        routes = []
        for settings in (base, with_it):
            router = Router.from_settings(settings)
            router.memory = memory
            chosen, reason, totals = router._choose(request, list(candidates))
            routes.append((chosen.key, reason, totals))
        assert routes[0] == routes[1]
