"""The 0.12 exit criterion, simulated in CI: two replicas, each an engine prefix cache of K
chunks (LRU, a prompt kept only as a leading run), fed the bench's shared-prefix workload as
``Workload`` draws it, in the bench's closed loop (16 requests in flight, each ending in the
order it began; 12 slots per replica). The router's default profile keeps each group on one
replica, so each caches about half the groups; round robin makes both cache them all, which
one cache of K cannot hold (G x L is about 1.5 K)."""

from __future__ import annotations

import collections

from omnia_infer.bootstrap.commands.tools.bench.load.workload import Workload
from omnia_infer.bootstrap.commands.tools.bench.plan import BenchPlan
from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.router import Candidate, Router

GROUPS = 24
IN_FLIGHT = 16
SLOTS = 12
REQUESTS = 2000


class NullMeter:
    def routed(self, reason):
        pass

    def prefix_chunks(self, matched, missed):
        pass

    def saturated(self, action):
        pass


class EngineCache:
    """An engine's prefix cache: LRU over chunks, a hit only as a leading run."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.held: collections.OrderedDict[int, None] = collections.OrderedDict()

    def serve(self, chunks) -> int:
        hits = 0
        for chunk in chunks:
            if chunk not in self.held:
                break
            hits += 1
        for chunk in reversed(chunks):
            self.held[chunk] = None
            self.held.move_to_end(chunk)
        while len(self.held) > self.capacity:
            self.held.popitem(last=False)
        return hits


def _hit_rate(settings: RoutingSettings) -> float:
    workload = Workload(BenchPlan("http://127.0.0.1:1", "m", shared_prefix=6000,
                                  prefix_groups=GROUPS))
    requests = [Router.read(workload.body(n), {}) for n in range(1, REQUESTS + 1)]
    prefix_chunks = min(len(r.chunks) for r in requests)
    capacity = int(GROUPS * prefix_chunks / 1.5)
    router = Router.from_settings(settings, model="m")
    keys = ("r0/1", "r1/1")
    caches = {key: EngineCache(capacity) for key in keys}
    loads = dict.fromkeys(keys, 0)
    in_flight: collections.deque[str] = collections.deque()
    hits = total = 0
    for request in requests:
        if len(in_flight) == IN_FLIGHT:
            loads[in_flight.popleft()] -= 1
        candidates = [Candidate(k, loads[k], max(0, loads[k] - SLOTS), SLOTS) for k in keys]
        key = router.route(request, candidates, NullMeter())
        loads[key] += 1
        in_flight.append(key)
        hits += caches[key].serve(request.chunks)
        total += len(request.chunks)
    return hits / total


def test_the_default_profile_caches_more_than_round_robin():
    default = _hit_rate(RoutingSettings())
    round_robin = _hit_rate(RoutingSettings(filters=(), picker="round_robin"))
    assert default > round_robin + 0.1, (default, round_robin)
