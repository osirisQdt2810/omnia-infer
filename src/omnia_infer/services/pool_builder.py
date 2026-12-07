"""``WorkerPoolBuilder``: the shape a service needs to turn a resolved model into a
:class:`~omnia_infer.serving.PendingRegistration`, without depending on
:class:`~omnia_infer.bootstrap.worker_pool_factory.WorkerPoolFactory` itself — ``services``
never imports ``bootstrap`` (the dependency order runs the other way, §3.1's layering rule);
a ``Protocol`` here is the seam a concrete factory built in ``bootstrap`` satisfies structurally,
with no import needed in either direction but this one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from omnia_infer_client.schemas.common import Mode

    from omnia_infer.catalog.model_spec import ModelSpec
    from omnia_infer.catalog.model_variant import ModelVariant
    from omnia_infer.core.home.hand_models import ModelSpec as HandModelSpec
    from omnia_infer.serving import PendingRegistration


class WorkerPoolBuilder(Protocol):
    """A catalog pick, or a hand config, resolved into something a
    :class:`~omnia_infer.serving.ModelManager` can register."""

    def build(self, spec: "ModelSpec", mode: "Mode",
             variant: "ModelVariant") -> "PendingRegistration":
        ...

    def build_hand(self, spec: "HandModelSpec") -> "PendingRegistration":
        ...
