"""``AppleVisionReader`` against a fake Vision and Quartz: macOS only, lines in pixels from
Vision's normalised bottom-left coordinates, each word's box from its UTF-16 range."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from omnia_infer.engines.ocr.backends.rapidocr.worker.apple.reader import AppleVisionReader


class _Point:
    def __init__(self, x, y):
        self.x, self.y = x, y


class _Rect:
    """A Vision quadrilateral, normalised, origin bottom left."""

    def __init__(self, x0, y0, x1, y1):
        self._x0, self._y0, self._x1, self._y1 = x0, y0, x1, y1

    def topLeft(self):  # noqa: N802 - Vision's names
        return _Point(self._x0, self._y1)

    def topRight(self):  # noqa: N802
        return _Point(self._x1, self._y1)

    def bottomRight(self):  # noqa: N802
        return _Point(self._x1, self._y0)

    def bottomLeft(self):  # noqa: N802
        return _Point(self._x0, self._y0)


class _Candidate:
    def __init__(self, text, confidence, ranges):
        self.text, self._confidence, self.ranges = text, confidence, ranges
        self.asked: list[tuple[int, int]] = []

    def string(self):
        return self.text

    def confidence(self):
        return self._confidence

    def boundingBoxForRange_error_(self, span, error):  # noqa: N802
        self.asked.append(span)
        return self.ranges.get(span), None


class _Observation(_Rect):
    def __init__(self, rect, candidate):
        super().__init__(*rect)
        self.candidate = candidate

    def topCandidates_(self, count):  # noqa: N802
        return [self.candidate]


class _Image:
    size = (200, 100)

    def convert(self, mode):
        return self

    def tobytes(self):
        return b"\0" * (200 * 100 * 4)


@pytest.fixture
def fake_vision(monkeypatch):
    seen: dict = {}

    class _Request:
        def setRecognitionLevel_(self, level):  # noqa: N802
            seen["level"] = level

        def setUsesLanguageCorrection_(self, on):  # noqa: N802
            seen["correction"] = on

        def setRecognitionLanguages_(self, languages):  # noqa: N802
            seen["languages"] = languages

        def results(self):
            return seen["results"]

    class _Handler:
        def initWithCGImage_options_(self, image, options):  # noqa: N802
            seen["image"] = image
            return self

        def performRequests_error_(self, requests, error):  # noqa: N802
            return True, None

    vision = types.SimpleNamespace(
        VNImageRequestHandler=types.SimpleNamespace(alloc=_Handler),
        VNRecognizeTextRequest=types.SimpleNamespace(alloc=lambda: types.SimpleNamespace(
            init=_Request)),
        VNRequestTextRecognitionLevelAccurate=0)
    quartz = types.SimpleNamespace(
        CGDataProviderCreateWithCFData=lambda data: ("provider", len(data)),
        CGImageCreate=lambda *args: ("cgimage", args[0], args[1]),
        CGColorSpaceCreateDeviceRGB=lambda: "rgb", kCGImageAlphaNoneSkipLast=5,
        kCGRenderingIntentDefault=0)
    monkeypatch.setitem(sys.modules, "Vision", vision)
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    return seen


def test_only_macos_has_it(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert not AppleVisionReader.available()


def test_macos_has_it_where_vision_imports(monkeypatch, fake_vision):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert AppleVisionReader.available()


def test_a_word_s_start_is_in_utf16_code_units():
    assert AppleVisionReader._words("đọc  to 😀 rõ") == [(0, "đọc"), (5, "to"), (8, "😀"),
                                                         (11, "rõ")]


def test_a_line_and_its_words_in_pixels(fake_vision):
    candidate = _Candidate("serve soup", 1.0, {(0, 5): _Rect(0.1, 0.6, 0.3, 0.8)})
    fake_vision["results"] = [_Observation((0.1, 0.6, 0.6, 0.8), candidate)]
    reader = AppleVisionReader("m", Path("."))
    reader.load()
    (line,) = reader.read(_Image(), "vi")
    assert fake_vision["languages"] == ["vi-VT"] and fake_vision["correction"] is True
    assert fake_vision["image"] == ("cgimage", 200, 100)
    assert line.box.as_list() == [20, 20, 120, 40] and line.confidence == 1.0
    assert line.text == "serve soup"
    # "serve" has a box of its own; "soup" got none from Vision, so it shares the line's.
    assert [(w.text, w.box.as_list()) for w in line.words] == [
        ("serve", [20, 20, 60, 40]), ("soup", [20, 20, 120, 40])]
    assert candidate.asked == [(0, 5), (6, 4)]


def test_english_is_vision_s_en_us(fake_vision):
    fake_vision["results"] = []
    reader = AppleVisionReader("m", Path("."))
    reader.load()
    assert reader.read(_Image(), "en") == () and fake_vision["languages"] == ["en-US"]
