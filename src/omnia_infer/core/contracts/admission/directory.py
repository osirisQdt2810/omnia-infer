"""``ModelDirectory``: which models a request may name, and where each runs: the coordinator's
answer to the gateway, in this process or over the line.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Optional, Protocol

if TYPE_CHECKING:
    from omnia_infer.client.schemas.openai.models import ModelObject
    from omnia_infer.client.schemas.values import Mode, ModelRef


class ModelDirectory(Protocol):
    def resolve(self, kind: str, model_id: str, mode: Optional["Mode"] = None) -> "ModelRef":
        """The model and mode a request for ``kind`` naming ``model_id`` runs on.

        Raises:
            ~omnia_infer.core.errors.InferFailure: it is not installed, or cannot run here.
        """

    def ensure(self, ref: "ModelRef") -> None:
        """``ref`` ready to be asked for: its replicas are known to the coordinator."""

    def listing(self) -> Iterable["ModelObject"]:
        """Every model a request may name right now."""
