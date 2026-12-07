"""``WriteLock``: the admin CLI's own write, held under the SAME ``HomeLock`` ``serve`` takes —
a CLI write refuses, instead of racing a live gateway's own install/selection state (or another
CLI write on the same home), the moment one already holds it."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator

from omnia_infer.core.home import HomeLock

if TYPE_CHECKING:
    from pathlib import Path


class WriteLock:
    """One home's own gateway lock (``state/gateway.lock``), held only for the span of one CLI
    write; released the moment it ends, successfully or not."""

    #: Not a real server: distinguishes a CLI write's own, momentary hold from an actual
    #: ``serve``'s in the lock file's own ``port`` field.
    _NOT_SERVING = 0

    def __init__(self, lock_file: "Path") -> None:
        self._lock = HomeLock(lock_file)

    @contextmanager
    def held(self) -> Iterator[None]:
        """Raises :class:`~omnia_infer.core.home.HomeInUse` when a live gateway, or another CLI
        write, already holds this home."""
        self._lock.acquire(self._NOT_SERVING)
        try:
            yield
        finally:
            self._lock.release()
