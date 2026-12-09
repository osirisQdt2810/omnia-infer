"""The router's scorers, each registered under its module's name (``@register_scorer``).

    load.py     LoadScorer: fewer requests under way, higher
    prefix.py   PrefixScorer: more of the prompt's start sent there before, higher
    session.py  SessionScorer: the replica the session went to last
"""

from omnia_infer.inference.serving.routing.scorers.load import LoadScorer
from omnia_infer.inference.serving.routing.scorers.prefix import PrefixScorer
from omnia_infer.inference.serving.routing.scorers.session import SessionScorer

__all__ = ["LoadScorer", "PrefixScorer", "SessionScorer"]
