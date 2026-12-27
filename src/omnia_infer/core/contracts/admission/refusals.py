"""Why a request is not served right now: said by the coordinator or the router, answered by the
gateway with a ``Retry-After``, in this process or over the line. Each says for itself what it is
called on the line (``reason``) and what the client is told (:meth:`NotNow.failure`).

    RefusalReason          what each is called on the line
    NotNow                 what they have in common
    QueueFull, Displaced   no place to wait, or it went to somebody else
    LoadTimeout            the model did not finish loading in time
    Saturated              every replica has too many requests waiting
    InsufficientMemory     the chosen device lacks the memory the model needs
    DevicesInUse           every device is another user's
    EnsureRefused          no device could be found for it
    REFUSALS               each by its reason
"""

from __future__ import annotations

import abc
import enum
from typing import TYPE_CHECKING, ClassVar, Iterable, Mapping

from omnia_infer.core.failures import (
    DisplacedFailure,
    EngineBusyFailure,
    GpuUnavailable,
    ModelNotReady,
    QueueFullFailure,
    SaturatedFailure,
)

if TYPE_CHECKING:
    from omnia_infer.client.schemas.values import ModelRef
    from omnia_infer.core.errors import InferFailure


class RefusalReason(enum.Enum):
    """Why the supervisor would not admit a request: each the coordinator's "not now"."""

    UNSPECIFIED = 0
    QUEUE_FULL = 1
    DISPLACED = 2
    LOAD_TIMEOUT = 3
    SATURATED = 4
    ENGINE_BUSY = 5
    INSUFFICIENT_MEMORY = 6
    IN_USE_BY_ANOTHER_USER = 7
    NOT_REGISTERED = 8
    UNAVAILABLE = 9


class NotNow(RuntimeError, abc.ABC):
    """Not now: a thing to wait out, never a bug to report."""

    #: What it is called on the line to a gateway worker (``omnia.gateway.v1``).
    reason: ClassVar[RefusalReason]
    #: What the client is told besides, where one reason stands for several (``reason_code``).
    reason_code: ClassVar[str] = ""

    def __init__(self, message: str = "", retry_after: int = 0) -> None:
        """``retry_after``: seconds, where who refuses knows them (0: the failure's own)."""
        super().__init__(message)
        self.retry_after = retry_after

    @abc.abstractmethod
    def failure(self, ref: "ModelRef") -> "InferFailure":
        """What a client that asked for ``ref`` is answered."""


class QueueFull(NotNow):
    """The waiting room is full, or the wait timed out. Try again shortly."""

    reason = RefusalReason.QUEUE_FULL

    def failure(self, ref: "ModelRef") -> "InferFailure":
        return QueueFullFailure(str(self))


class Displaced(QueueFull):
    """Its place went to a tenant under its fair share, or of a higher priority."""

    reason = RefusalReason.DISPLACED

    def failure(self, ref: "ModelRef") -> "InferFailure":
        return DisplacedFailure(str(self))


class LoadTimeout(NotNow):
    """The model did not finish loading (or find room to load) within the wait allowed; it may
    still be loading. Try again shortly."""

    reason = RefusalReason.LOAD_TIMEOUT
    #: Seconds a client is told to wait before it asks again for a model still loading.
    loading_retry_after: ClassVar[int] = 15

    def failure(self, ref: "ModelRef") -> "InferFailure":
        return ModelNotReady(f"{ref.id!r} is still loading: {self}", model=ref.id,
                             mode=ref.mode.value, missing="load",
                             retry_after=self.loading_retry_after)


class Saturated(NotNow):
    """Every replica of the model has too many requests waiting; try again shortly."""

    reason = RefusalReason.SATURATED

    def __init__(self, message: str = "", retry_after: int = 5) -> None:
        super().__init__(message, retry_after)

    def failure(self, ref: "ModelRef") -> "InferFailure":
        return SaturatedFailure(str(self), retry_after=self.retry_after)


class _NoDevice(NotNow):
    """The device a model needs cannot be had: ``gpu_unavailable``, with why."""

    def failure(self, ref: "ModelRef") -> "InferFailure":
        return GpuUnavailable(str(self), reason_code=self.reason_code)


class InsufficientMemory(_NoDevice):
    """``launch()`` refuses: the chosen device has less free memory than the model needs, so
    starting the engine would only fail inside it; or the engine started and ran out of GPU
    memory before it was ready (its ``EngineProcess`` reads that from its log)."""

    reason = RefusalReason.INSUFFICIENT_MEMORY
    reason_code = "insufficient_memory"


class DevicesInUse(_NoDevice):
    """Every GPU holds another user's process (``[devices] exclusive``): nothing is started on
    a shared card, and nothing of anyone else's is touched."""

    reason = RefusalReason.IN_USE_BY_ANOTHER_USER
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


class EnsureRefused(NotNow):
    """The coordinator could not start a replica for the request (``engine_busy``)."""

    reason = RefusalReason.ENGINE_BUSY

    def failure(self, ref: "ModelRef") -> "InferFailure":
        return EngineBusyFailure(f"{ref.id!r} cannot start right now: {self}")


REFUSALS: Mapping[RefusalReason, type[NotNow]] = {refusal.reason: refusal for refusal in (
    QueueFull, Displaced, LoadTimeout, Saturated, InsufficientMemory, DevicesInUse, EnsureRefused)}
