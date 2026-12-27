"""What an image engine implements: load one model, then paint."""

from __future__ import annotations

import abc
from typing import Any, ClassVar

from omnia_infer.engines.worker.base import EngineWorker
from omnia_infer.engines.worker.server import Front


class Painter(EngineWorker):
    title: ClassVar[str] = "omnia-infer: image"

    @abc.abstractmethod
    def paint(self, prompt: str, width: int, height: int) -> Any:
        """One picture (Pillow's ``Image``) of ``prompt``; both sides are multiples of 8."""

    def front(self) -> Front:
        from omnia_infer.engines.image.worker.front import ImagesFront

        return ImagesFront(self)
