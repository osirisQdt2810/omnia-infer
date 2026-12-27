"""``MachineReader``: the one of this engine's two readers that this machine runs.

PP-OCRv6 reads everywhere. Apple's Vision reads on a Mac only, a page several times faster at about
the same accuracy (``scripts/bench/ocr_engines.py``). ``ReaderSettings``: which is asked for.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any

from omnia_infer.engines.ocr.backends.rapidocr.worker.apple.reader import AppleVisionReader
from omnia_infer.engines.ocr.backends.rapidocr.worker.ppocr.reader import RapidOcrReader
from omnia_infer.engines.ocr.worker.base import PageReader
from omnia_infer.engines.ocr.worker.layout.geometry import TextLine


@dataclasses.dataclass(frozen=True)
class ReaderSettings:
    #: ``OMNIA_INFER_OCR_READER``: "auto" (Apple's where it runs, else the model), "native" (the
    #: same, and the log says so where there is none) or "model".
    reader: str = "auto"


class MachineReader(PageReader):
    """Picks it as it is made; every question goes on to it."""

    Settings = ReaderSettings

    def __init__(self, model_id: str, model_dir: Path, settings: Any = None) -> None:
        super().__init__(model_id, model_dir, settings)
        self.reader = self._picked()(model_id, model_dir)
        self.name, self.languages = self.reader.name, self.reader.languages

    def _picked(self) -> type[PageReader]:
        if self.settings.reader != "model" and AppleVisionReader.available():
            return AppleVisionReader
        if self.settings.reader == "native":
            print("OMNIA_INFER_OCR_READER=native: no native reader runs here; reading with the "
                  "model", file=sys.stderr, flush=True)
        return RapidOcrReader

    @property
    def loaded(self) -> bool:
        return self.reader.loaded

    def load(self) -> None:
        self.reader.load()

    def read(self, image: Any, language: str) -> tuple[TextLine, ...]:
        return self.reader.read(image, language)
