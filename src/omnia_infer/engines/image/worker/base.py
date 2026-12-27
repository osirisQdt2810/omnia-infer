"""What an image engine implements: load one model, then make pictures from words."""

from __future__ import annotations

import abc
from typing import Any, ClassVar

from omnia_infer.engines.worker.base import EngineWorker
from omnia_infer.engines.worker.server import WorkerApi


class ImageGenerator(EngineWorker):
    """Checks the size asked for, and sends the picture an engine makes as a PNG."""

    title: ClassVar[str] = "omnia-infer: image"

    @abc.abstractmethod
    def generate(self, prompt: str, width: int, height: int) -> Any:
        """One picture (Pillow's ``Image``) of ``prompt``; both sides are multiples of 8."""

    def api(self) -> WorkerApi:
        from omnia_infer.engines.image.worker.api import ImagesApi

        return ImagesApi(self)
