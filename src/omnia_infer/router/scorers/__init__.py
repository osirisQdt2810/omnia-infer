"""The router's scorers, each registered under its module's name (``@register_scorer``).

    load.py     LoadScorer: fewer requests under way, higher
    prefix.py   PrefixScorer: more of the prompt's start held there (precise) or sent there
                before (approximate), higher
    session.py  SessionScorer: the replica the session went to last
    kv_room.py  KvRoomScorer: more of its KV cache free, higher
    kv_overlap.py  KvOverlapScorer: Dynamo's cost, load plus the share of the prompt to
                prefill, lower; a precise route only (0.19)
"""

from omnia_infer.router.scorers.kv_overlap.scorer import KvOverlapScorer
from omnia_infer.router.scorers.kv_room.scorer import KvRoomScorer
from omnia_infer.router.scorers.load.scorer import LoadScorer
from omnia_infer.router.scorers.prefix.scorer import PrefixScorer
from omnia_infer.router.scorers.session.scorer import SessionScorer

__all__ = ["KvOverlapScorer", "KvRoomScorer", "LoadScorer", "PrefixScorer", "SessionScorer"]
