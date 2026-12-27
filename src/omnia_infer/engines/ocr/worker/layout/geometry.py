"""What a reader sees on a page, as plain values: boxes, words and lines (1.6, D51).

Holds: ``Box``, ``Word``, ``TextLine``.

Every coordinate is a pixel of the page image the reader ran on (a PDF page rendered at the
request's dpi), the origin at its top left, y growing downwards. Stdlib only: the layout runs in
any engine's env and in the tests without one.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Iterable, Sequence


@dataclasses.dataclass(frozen=True)
class Box:
    """An axis-aligned rectangle, ``(x0, y0)`` its top left and ``(x1, y1)`` its bottom right."""

    x0: float
    y0: float
    x1: float
    y1: float

    @classmethod
    def around(cls, points: Iterable[Sequence[float]]) -> "Box":
        """The smallest box holding every ``(x, y)`` of ``points`` (a reader's quadrilateral)."""
        xs, ys = zip(*((float(p[0]), float(p[1])) for p in points), strict=True)
        return cls(min(xs), min(ys), max(xs), max(ys))

    @classmethod
    def union(cls, boxes: Iterable["Box"]) -> "Box":
        boxes = tuple(boxes)
        return cls(min(b.x0 for b in boxes), min(b.y0 for b in boxes),
                   max(b.x1 for b in boxes), max(b.y1 for b in boxes))

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    def as_list(self) -> list[int]:
        """``[x0, y0, x1, y1]`` rounded to whole pixels: the reply's ``bbox``."""
        return [round(self.x0), round(self.y0), round(self.x1), round(self.y1)]


@dataclasses.dataclass(frozen=True)
class Word:
    """One recognised word: its text, where it is, and how sure the reader is (0..1)."""

    text: str
    box: Box
    confidence: float


@dataclasses.dataclass(frozen=True)
class TextLine:
    """One line of text as a reader returns it: its words left to right, its box, its confidence
    (0..1) and its quadrilateral (top left, top right, bottom right, bottom left: the tilted
    line's own corners; its box's when the reader gives none), which the reading order turns
    straight before it cuts the page."""

    words: tuple[Word, ...]
    box: Box
    confidence: float
    quad: tuple[tuple[float, float], ...] = ()

    @property
    def corners(self) -> tuple[tuple[float, float], ...]:
        box = self.box
        return self.quad or ((box.x0, box.y0), (box.x1, box.y0), (box.x1, box.y1),
                             (box.x0, box.y1))

    @property
    def angle(self) -> float:
        """Its slope in radians (y grows downwards: negative when it climbs to the right)."""
        (x0, y0), (x1, y1) = self.corners[0], self.corners[1]
        return math.atan2(y1 - y0, x1 - x0)

    def straightened(self, angle: float, cx: float, cy: float) -> Box:
        """The box holding its corners turned by ``angle`` radians about ``(cx, cy)``: tight
        when the turn undoes its own slope."""
        cos, sin = math.cos(angle), math.sin(angle)
        return Box.around((cx + (x - cx) * cos - (y - cy) * sin,
                           cy + (x - cx) * sin + (y - cy) * cos) for x, y in self.corners)

    @property
    def text(self) -> str:
        return " ".join(word.text for word in self.words)

    @classmethod
    def joined(cls, lines: Sequence["TextLine"]) -> "TextLine":
        """Pieces of one row (a reader that split a line in two), left to right, as one line."""
        if len(lines) == 1:
            return lines[0]
        ordered = sorted(lines, key=lambda line: line.box.x0)
        words = tuple(word for line in ordered for word in line.words)
        return cls(words, Box.union(line.box for line in ordered),
                   cls.mean_confidence(ordered))

    @staticmethod
    def mean_confidence(lines: Sequence["TextLine"]) -> float:
        """Confidence averaged over characters, so a long line counts for more than a stray
        mark; 0 for no line."""
        weights = [max(1, len(line.text)) for line in lines]
        if not weights:
            return 0.0
        return sum(w * line.confidence for w, line in zip(weights, lines, strict=True)) / sum(
            weights)
