"""Shedding load when a model's every replica is saturated (§6.2's saturation detector), as the
gateway counts it (D11): every candidate has :attr:`SaturationDetector.waiting` or more requests
waiting for a slot. ``shadow`` (the default) counts and logs; ``enforce`` refuses (429).

Holds: ``Saturated`` (the refusal, raised by the router) and ``SaturationDetector``.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Callable, ClassVar, Optional, Sequence

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home.tables import SATURATION_MODES

if TYPE_CHECKING:
    from omnia_infer.inference.serving.routing.base import Candidate

_LOG = logging.getLogger(__name__)


class Saturated(RuntimeError):
    """Every replica of the model has too many requests waiting; try again shortly."""

    def __init__(self, message: str, retry_after: int = 5) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class SaturationDetector:
    """One pool's saturation verdict, per route."""

    #: A saturated pool is logged at most once per this many seconds.
    log_every_seconds: ClassVar[float] = 60.0

    def __init__(self, mode: str = "shadow", waiting: int = 8, *, model: str = "",
                 clock: Callable[[], float] = time.monotonic) -> None:
        """Raises ConfigError: ``mode`` is not one of ``SATURATION_MODES``."""
        if mode not in SATURATION_MODES:
            raise ConfigError(f"saturation must be one of {', '.join(SATURATION_MODES)}, not "
                              f"{mode!r}")
        self.mode = mode
        self.waiting = waiting
        self.model = model
        self._clock = clock
        self._count = 0
        self._logged_at: Optional[float] = None

    def verdict(self, candidates: Sequence["Candidate"]) -> Optional[str]:
        """None (off, no candidates, or one below :attr:`waiting`); ``shadow``; or ``refused``
        (``enforce``). A saturated pool is logged at INFO at most once per
        :attr:`log_every_seconds`, with the count so far."""
        if self.mode == "off" or not candidates \
                or any(c.waiting < self.waiting for c in candidates):
            return None
        self._count += 1
        verdict = "refused" if self.mode == "enforce" else "shadow"
        now = self._clock()
        if self._logged_at is None or now - self._logged_at >= self.log_every_seconds:
            self._logged_at = now
            _LOG.info("[%s] saturated: every replica has %d or more requests waiting for a "
                      "slot (%s; %d time(s) so far)", self.model, self.waiting, verdict,
                      self._count)
        return verdict
