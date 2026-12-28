"""``ImageEngine``: what every engine of this kind offers the gateway. Text to image."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Kind
from omnia_infer.engines.base import WorkerEngine


class ImageEngine(WorkerEngine):
    """Words in, a picture out."""

    kind: ClassVar[Kind] = Kind.IMAGE
