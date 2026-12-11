"""The router's scorers, each registered under its module's name (``@register_scorer``).

    load.py     LoadScorer: fewer requests under way, higher
    prefix.py   PrefixScorer: more of the prompt's start held there (precise) or sent there
                before (approximate), higher
    session.py  SessionScorer: the replica the session went to last
    kv_room.py  KvRoomScorer: more of its KV cache free, higher
"""

from omnia_infer.inference.serving.routing.scorers.kv_room import KvRoomScorer
from omnia_infer.inference.serving.routing.scorers.load import LoadScorer
from omnia_infer.inference.serving.routing.scorers.prefix import PrefixScorer
from omnia_infer.inference.serving.routing.scorers.session import SessionScorer

__all__ = ["KvRoomScorer", "LoadScorer", "PrefixScorer", "SessionScorer"]
