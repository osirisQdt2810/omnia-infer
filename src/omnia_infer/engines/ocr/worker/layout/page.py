"""``PageLayout``: one page's text as blocks, lines and words, and as plain text (1.6, D51).

A block is one paragraph in reading order (:class:`~omnia_infer.engines.ocr.worker.layout.
reading_order.ReadingOrder`); its lines are top to bottom, their words left to right. The plain
text keeps that order: a line per line, a blank line between paragraphs (and so between
columns).
"""

from __future__ import annotations

from typing import Any, Sequence

from omnia_infer.engines.ocr.worker.layout.geometry import Box, TextLine
from omnia_infer.engines.ocr.worker.layout.reading_order import ReadingOrder


class PageLayout:
    """A page's paragraphs, ready to be written as the reply's ``blocks`` and ``text``."""

    def __init__(self, paragraphs: Sequence[Sequence[TextLine]]) -> None:
        self.paragraphs = tuple(tuple(lines) for lines in paragraphs if lines)

    @classmethod
    def of(cls, lines: Sequence[TextLine]) -> "PageLayout":
        """The layout of a reader's ``lines``, in reading order."""
        return cls(ReadingOrder(lines).paragraphs())

    @property
    def text(self) -> str:
        return "\n\n".join("\n".join(line.text for line in lines) for lines in self.paragraphs)

    def blocks(self) -> list[dict[str, Any]]:
        """The reply's ``blocks``: each with its ``bbox``, ``confidence`` and ``lines``, each line
        with its ``text``, ``bbox``, ``confidence`` and ``words``."""
        return [{"bbox": Box.union(line.box for line in lines).as_list(),
                 "confidence": self._rounded(TextLine.mean_confidence(lines)),
                 "lines": [self._line(line) for line in lines]}
                for lines in self.paragraphs]

    def _line(self, line: TextLine) -> dict[str, Any]:
        return {"text": line.text, "bbox": line.box.as_list(),
                "confidence": self._rounded(line.confidence),
                "words": [{"text": word.text, "bbox": word.box.as_list(),
                           "confidence": self._rounded(word.confidence)}
                          for word in line.words]}

    @staticmethod
    def _rounded(value: float) -> float:
        return round(min(1.0, max(0.0, float(value))), 4)
