"""``RapidOcrReader``: PP-OCRv6 (text detection, then recognition) on ONNX Runtime, through
RapidOCR, on any platform's CPU (1.6, D51).

The weights are the model's pinned files (``detector.onnx``, ``recognizer.onnx``), fetched by
the gateway before the worker starts and checked here; RapidOCR is pointed at them, so it
never downloads anything itself. The recogniser carries its own character table. PP-OCRv6's
small models are multilingual (Latin scripts, Vietnamese among them): the request's language
narrows nothing in the model, it only has to be one this reader declares.
"""

from __future__ import annotations

from typing import Any, ClassVar

from omnia_infer.engines.ocr.worker.layout.geometry import Box, TextLine, Word
from omnia_infer.engines.ocr.worker.readers.base import Reader, register_reader

#: The model's files, by the names its ``[[weights]]`` row writes them under.
DETECTOR = "detector.onnx"
RECOGNIZER = "recognizer.onnx"


@register_reader("rapidocr")
class RapidOcrReader(Reader):
    languages: ClassVar[tuple[str, ...]] = ("en",)

    _engine: Any = None

    @property
    def loaded(self) -> bool:
        return self._engine is not None

    def load(self) -> None:
        from rapidocr import RapidOCR

        for name in (DETECTOR, RECOGNIZER):
            if not (self.model_dir / name).is_file():
                raise FileNotFoundError(f"{name} is not in {self.model_dir}; it should have "
                                        "been fetched before this model was started")
        self._engine = RapidOCR(params={
            "Global.log_level": "error",
            # Pages arrive upright; the angle classifier is one more model and a third of the time.
            "Global.use_cls": False,
            "Global.return_word_box": True,
            "Det.model_path": str(self.model_dir / DETECTOR),
            "Rec.model_path": str(self.model_dir / RECOGNIZER),
        })

    def read(self, image: Any, language: str) -> tuple[TextLine, ...]:
        import numpy as np

        result = self._engine(np.asarray(image.convert("RGB")))
        if result.boxes is None:
            return ()
        lines = []
        for quad, text, score, words in zip(result.boxes, result.txts, result.scores,
                                            result.word_results, strict=False):
            lines.append(self._line([tuple(p) for p in quad], text, float(score), words))
        return tuple(lines)

    @staticmethod
    def _line(quad: list, text: str, score: float, words: Any) -> TextLine:
        found = tuple(Word(str(word), Box.around(points), float(confidence))
                      for word, confidence, points in (words or ()) if points and str(word))
        if not found:  # no word boxes: the line as one word per space, sharing its box
            found = tuple(Word(part, Box.around(quad), score) for part in text.split())
        return TextLine(found, Box.around(quad), score,
                        tuple((float(x), float(y)) for x, y in quad))
