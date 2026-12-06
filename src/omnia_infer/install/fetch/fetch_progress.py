"""``FetchProgress``: ``progress(done, total)`` in bytes — the one callback shape every fetch
reports through."""

from __future__ import annotations

from typing import Callable

FetchProgress = Callable[[int, int], None]


def no_progress(_done: int, _total: int) -> None:
    """A fetch that nobody is watching."""
