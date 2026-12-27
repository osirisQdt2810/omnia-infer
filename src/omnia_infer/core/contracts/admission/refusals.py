"""Why a request is not served right now: said by the coordinator, answered by the gateway with
503 and a ``Retry-After``, in this process or over the line.

    QueueFull, Displaced   no place to wait, or it went to somebody else
    LoadTimeout            the model did not finish loading in time
    InsufficientMemory     the chosen device lacks the memory the model needs
    DevicesInUse           every device is another user's
"""

from __future__ import annotations

from typing import Iterable


class QueueFull(RuntimeError):
    """The waiting room is full, or the wait timed out. Try again shortly."""


class Displaced(QueueFull):
    """Its place went to a tenant under its fair share, or of a higher priority."""


class LoadTimeout(RuntimeError):
    """The model did not finish loading (or find room to load) within the wait allowed; it may
    still be loading. Try again shortly."""


class InsufficientMemory(RuntimeError):
    """``launch()`` refuses: the chosen device has less free memory than the model needs, so
    starting the engine would only fail inside it; or the engine started and ran out of GPU
    memory before it was ready (the serving layer's ``Worker`` reads that from its log). Either
    way the client gets ``gpu_unavailable`` (``reason_code``: ``insufficient_memory``)."""

    reason_code = "insufficient_memory"


class DevicesInUse(RuntimeError):
    """Every GPU holds another user's process (``[devices] exclusive``): nothing is started on
    a shared card, and nothing of anyone else's is touched."""

    reason_code = "in_use_by_another_user"

    @classmethod
    def everywhere(cls) -> DevicesInUse:
        return cls("every GPU is in use by another user; nothing is started on a shared GPU")

    @classmethod
    def held(cls, device_ids: Iterable[str]) -> DevicesInUse:
        """Every GPU this server holds has become another user's too, and ``[devices]
        max_gpus`` lets it take no other."""
        return cls(f"{', '.join(device_ids)} is now in use by another user, and "
                   "[devices] max_gpus allows no other GPU")
