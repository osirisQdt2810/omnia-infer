"""``AppleVisionReader``: Apple's Vision framework (``VNRecognizeTextRequest``, accurate level,
language correction on) through PyObjC, macOS only (1.6, D51).

The native reader: no weights to fetch (the model ships with macOS) and it runs on the Neural
Engine, several times faster than PP-OCRv6 on the CPU at about the same accuracy on a scanned
page (``scripts/bench/ocr_engines.py``). Vision returns lines; each word's box comes from the
line's ``boundingBoxForRange`` over that word's characters.
"""

from __future__ import annotations

import sys
from typing import Any, ClassVar

from omnia_infer.engines.ocr.worker.layout.geometry import Box, TextLine, Word
from omnia_infer.engines.ocr.worker.readers.base import Reader, register_reader

#: A request's ISO 639-1 language -> Vision's own code for it.
VISION_LANGUAGES = {"en": "en-US", "vi": "vi-VT"}


@register_reader("apple_vision")
class AppleVisionReader(Reader):
    native: ClassVar[bool] = True
    #: Vietnamese measured too (a self-made page: 1.6 % CER scanned, where PP-OCRv6 loses its
    #: diacritics, 16 %).
    languages: ClassVar[tuple[str, ...]] = ("en", "vi")

    _vision: Any = None

    @classmethod
    def available(cls) -> bool:
        if sys.platform != "darwin":
            return False
        try:
            import Vision  # noqa: F401
        except ImportError:
            return False
        return True

    @property
    def loaded(self) -> bool:
        return self._vision is not None

    def load(self) -> None:
        import Vision

        self._vision = Vision

    def read(self, image: Any, language: str) -> tuple[TextLine, ...]:
        Vision = self._vision
        width, height = image.size
        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(
            self._cg_image(image), None)
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setUsesLanguageCorrection_(True)
        request.setRecognitionLanguages_([VISION_LANGUAGES.get(language, "en-US")])
        ok, error = handler.performRequests_error_([request], None)
        if not ok:
            raise RuntimeError(f"Vision could not read the page: {error}")
        lines = []
        for observation in request.results() or ():
            candidates = observation.topCandidates_(1)
            if candidates:
                lines.append(self._line(observation, candidates[0], width, height))
        return tuple(line for line in lines if line.words)

    @staticmethod
    def _cg_image(image: Any) -> Any:
        """``image`` as a CGImage over its raw RGBA bytes (no encoding round trip)."""
        import Quartz

        rgba = image.convert("RGBA")
        width, height = rgba.size
        provider = Quartz.CGDataProviderCreateWithCFData(rgba.tobytes())
        return Quartz.CGImageCreate(
            width, height, 8, 32, 4 * width, Quartz.CGColorSpaceCreateDeviceRGB(),
            Quartz.kCGImageAlphaNoneSkipLast, provider, None, False,
            Quartz.kCGRenderingIntentDefault)

    @classmethod
    def _line(cls, observation: Any, candidate: Any, width: int, height: int) -> TextLine:
        text = str(candidate.string())
        confidence = float(candidate.confidence())

        def point(p: Any) -> tuple[float, float]:  # normalised, origin bottom left -> pixels
            return p.x * width, (1.0 - p.y) * height

        top_left, top_right = point(observation.topLeft()), point(observation.topRight())
        quad = (top_left, top_right, point(observation.bottomRight()),
                point(observation.bottomLeft()))
        words = []
        for start, word in cls._words(text):
            box = cls._word_box(candidate, start, len(word.encode("utf-16-le")) // 2, point)
            words.append(Word(word, box or Box.around(quad), confidence))
        return TextLine(tuple(words), Box.around(quad), confidence, quad)

    @staticmethod
    def _words(text: str) -> list[tuple[int, str]]:
        """Each word of ``text`` with its start in UTF-16 code units (NSString's indices)."""
        found, offset = [], 0
        for word in text.split():
            index = text.index(word, offset)
            found.append((len(text[:index].encode("utf-16-le")) // 2, word))
            offset = index + len(word)
        return found

    @staticmethod
    def _word_box(candidate: Any, start: int, length: int, point: Any) -> "Box | None":
        rectangle, _error = candidate.boundingBoxForRange_error_((start, length), None)
        if rectangle is None:
            return None
        return Box.around((point(rectangle.topLeft()), point(rectangle.topRight()),
                           point(rectangle.bottomRight()), point(rectangle.bottomLeft())))
