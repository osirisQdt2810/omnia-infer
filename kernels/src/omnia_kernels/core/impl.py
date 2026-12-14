"""``KernelImpl``: what every implementation of every op is (§6.12, D41).

Each op declares its own abstract base on this one (``ops/qmv4/impls/base.py``: the call's
signature); each backend's implementation subclasses that (``impls/metal``, ``impls/cpu``, ...).
The registry refuses an ``entry`` that is not a ``KernelImpl``.
"""

from __future__ import annotations

import abc
from typing import Any, Mapping


class KernelImpl(abc.ABC):
    """One implementation of one op, built once per process by the dispatcher."""

    @abc.abstractmethod
    def warmup(self, dtype: str, shape: tuple[int, ...], params: Mapping[str, int]) -> None:
        """Compile (if it compiles) and run ``shape`` once, before it serves: a failure here
        rejects the implementation for that shape, and the reference runs (§6.12: warmed up at
        start-up, never in the first request)."""

    @abc.abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run the op; the op's own base names the arguments."""
