"""Why a request is not served right now: said by the coordinator, answered by the gateway with
503 and a ``Retry-After``, in this process or over the line.

Holds: ``QueueFull``, ``Displaced``, ``LoadTimeout``.
"""

from __future__ import annotations


class QueueFull(RuntimeError):
    """The waiting room is full, or the wait timed out. Try again shortly."""


class Displaced(QueueFull):
    """Its place went to a tenant under its fair share, or of a higher priority."""


class LoadTimeout(RuntimeError):
    """The model did not finish loading (or find room to load) within the wait allowed; it may
    still be loading. Try again shortly."""
