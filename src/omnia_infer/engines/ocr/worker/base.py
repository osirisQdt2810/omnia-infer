"""What a page-reading engine implements: load what it reads with, then read a page's lines."""

from __future__ import annotations

import abc
from typing import Any, ClassVar

from omnia_infer.engines.ocr.worker.layout.geometry import TextLine
from omnia_infer.engines.worker.base import EngineWorker
from omnia_infer.engines.worker.server import WorkerApi


class PageReader(EngineWorker):
    """Opens the picture or the PDF, and puts the lines an engine reads into blocks."""

    title: ClassVar[str] = "omnia-infer: ocr"
    #: Its name in a reply.
    name: str = ""
    #: The languages it reads (ISO 639-1); a request for another is refused.
    languages: tuple[str, ...] = ("en",)

    @abc.abstractmethod
    def read(self, image: Any, language: str) -> tuple[TextLine, ...]:
        """The lines on ``image`` (a Pillow image in RGB), in any order, each with its words, box,
        confidence and slope, in the image's pixels. It is asked for one page at a time."""

    def api(self) -> WorkerApi:
        from omnia_infer.engines.ocr.worker.api import OcrApi

        return OcrApi(self)

    def describe(self) -> str:
        return self.name
