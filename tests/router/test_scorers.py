"""``load``, ``prefix`` (approximate and, 0.17, precise), ``session`` and ``kv_room``: each
scorer's rule, and its neutral answer with no evidence."""

from __future__ import annotations

from omnia_infer.router.base import NEUTRAL, Candidate
from omnia_infer.router.memory.affinity import AffinityMemory
from omnia_infer.router.request import RouteRequest
from omnia_infer.router.scorers.kv_room.scorer import KvRoomScorer
from omnia_infer.router.scorers.load.scorer import LoadScorer
from omnia_infer.router.scorers.prefix.scorer import PrefixScorer
from omnia_infer.router.scorers.session.scorer import SessionScorer


def _candidates(*loads):
    return [Candidate(f"r{i}/1", load=load, waiting=0, limit=8) for i, load in enumerate(loads)]


class TestLoad:
    def test_min_max_scaled(self):
        assert LoadScorer().score(RouteRequest(), _candidates(2, 6, 4), AffinityMemory()) == [
            1.0, 0.0, 0.5]

    def test_all_one_when_the_loads_are_equal(self):
        assert LoadScorer().score(RouteRequest(), _candidates(3, 3), AffinityMemory()) == [
            1.0, 1.0]
        assert LoadScorer().score(RouteRequest(), [], AffinityMemory()) == []


class TestPrefix:
    def test_the_share_of_the_leading_run_each_holds(self):
        memory = AffinityMemory()
        memory.prefixes.add("r0/1", [1, 2, 3, 4])
        memory.prefixes.add("r1/1", [1, 9])
        request = RouteRequest(chunks=(1, 2, 3, 4))
        assert PrefixScorer().score(request, _candidates(0, 0, 0), memory) == [1.0, 0.25, 0.0]

    def test_neutral_with_no_chunk(self):
        assert PrefixScorer().score(RouteRequest(), _candidates(0, 0), AffinityMemory()) == [
            NEUTRAL, NEUTRAL]


class TestSession:
    def test_its_replica_scores_one_the_others_zero(self):
        memory = AffinityMemory()
        memory.sessions.put("s", "r1/1")
        assert SessionScorer().score(RouteRequest(session="s"), _candidates(0, 0),
                                     memory) == [0.0, 1.0]

    def test_neutral_with_no_session_an_unknown_one_or_its_replica_not_here(self):
        memory = AffinityMemory()
        memory.sessions.put("s", "r9/1")
        neutral = [NEUTRAL, NEUTRAL]
        assert SessionScorer().score(RouteRequest(), _candidates(0, 0), memory) == neutral
        assert SessionScorer().score(RouteRequest(session="t"), _candidates(0, 0),
                                     memory) == neutral
        assert SessionScorer().score(RouteRequest(session="s"), _candidates(0, 0),
                                     memory) == neutral


class TestPrefixPrecise:
    BLOCKS = (1, 2, 3, 4)

    def _memory(self, size=16):
        memory = AffinityMemory()
        memory.prefixes.add("r0/1", [9])  # what approximate mode would read
        for key in ("r0/1", "r1/1"):
            memory.kv.reset(key, size)
        return memory

    def test_the_tier_weighted_share_of_the_leading_run_held(self):
        memory = self._memory()
        memory.kv.stored("r0/1", self.BLOCKS[:2], 1)
        memory.kv.stored("r1/1", self.BLOCKS, 2)  # on the CPU: half as good
        request = RouteRequest((9,), blocks=self.BLOCKS, block_tokens=16)
        assert PrefixScorer().score(request, _candidates(0, 0), memory) == [0.5, 0.5]
        memory.kv.stored("r1/1", self.BLOCKS[:1], 1)  # and on the GPU too: the fastest counts
        assert PrefixScorer().score(request, _candidates(0, 0), memory) == [0.5, 0.625]

    def test_a_partial_keying_is_a_share_of_its_estimated_whole(self):
        memory = self._memory()
        memory.kv.stored("r0/1", self.BLOCKS, 1)
        partial = RouteRequest((9,), blocks=self.BLOCKS, block_tokens=16, prompt_tokens=16 * 8)
        assert PrefixScorer().score(partial, _candidates(0, 0), memory) == [0.5, 0.0]
        whole = RouteRequest((9,), blocks=self.BLOCKS, block_tokens=16, prompt_tokens=16 * 4 + 7)
        assert PrefixScorer().score(whole, _candidates(0, 0), memory) == [1.0, 0.0]

    def test_approximate_when_one_candidate_is_not_live_or_a_size_differs(self):
        request = RouteRequest((9,), blocks=self.BLOCKS, block_tokens=16)
        memory = self._memory()
        memory.kv.retain({"r0/1"})
        assert PrefixScorer().score(request, _candidates(0, 0), memory) == [1.0, 0.0]
        memory = self._memory(size=32)
        assert PrefixScorer().score(request, _candidates(0, 0), memory) == [1.0, 0.0]
        no_blocks = RouteRequest((9,))
        assert PrefixScorer().score(no_blocks, _candidates(0, 0), self._memory()) == [1.0, 0.0]


class TestKvRoom:
    def test_the_free_share_clamped_and_neutral_when_unknown(self):
        candidates = [Candidate(f"r{i}/1", 0, 0, 8, kv_usage=u)
                      for i, u in enumerate((0.25, 1.5, -0.5, None))]
        assert KvRoomScorer().score(RouteRequest(), candidates, AffinityMemory()) == [
            0.75, 0.0, 1.0, NEUTRAL]
        assert not KvRoomScorer().abstains(RouteRequest(), candidates, AffinityMemory())

    def test_it_abstains_when_no_engine_says(self):
        assert KvRoomScorer().abstains(RouteRequest(), _candidates(1, 2), AffinityMemory())
        assert not LoadScorer().abstains(RouteRequest(), _candidates(1, 2), AffinityMemory())
