"""``ReadingOrder``: columns before rows, headings and folios in place, a scan's tilt undone,
pieces of a row joined, paragraphs split at a gap or an indent."""

from __future__ import annotations

import math

from omnia_infer.engines.ocr.worker.layout.geometry import Box, TextLine, Word
from omnia_infer.engines.ocr.worker.layout.reading_order import ReadingOrder

HEIGHT = 20
PITCH = 28


def _line(text: str, x: float, y: float, width: float = 400, tilt: float = 0.0,
          centre=(500.0, 700.0)) -> TextLine:
    """A line at ``(x, y)``, turned by ``tilt`` radians about ``centre`` (a scan's skew)."""
    cos, sin = math.cos(tilt), math.sin(tilt)

    def turn(px: float, py: float) -> tuple[float, float]:
        cx, cy = centre
        return (cx + (px - cx) * cos - (py - cy) * sin, cy + (px - cx) * sin + (py - cy) * cos)

    quad = (turn(x, y), turn(x + width, y), turn(x + width, y + HEIGHT), turn(x, y + HEIGHT))
    box = Box.around(quad)
    return TextLine(tuple(Word(part, box, 0.9) for part in text.split()), box, 0.9, quad)


def _texts(lines) -> list[list[str]]:
    return [[line.text for line in paragraph] for paragraph in ReadingOrder(lines).paragraphs()]


def _two_column_page(tilt: float = 0.0) -> list[TextLine]:
    lines = [_line("CHAPTER I", 400, 100, 200, tilt)]
    for column, x in (("L", 100), ("R", 560)):
        y = 200
        for paragraph in range(2):
            for row in range(3):
                lines.append(_line(f"{column}{paragraph}{row}", x, y, 400, tilt))
                y += PITCH
            y += 20  # paragraph spacing
    lines.append(_line("7", 495, 1300, 20, tilt))
    return lines


def test_nothing_reads_as_nothing():
    assert ReadingOrder([]).paragraphs() == ()
    assert ReadingOrder([TextLine((), Box(0, 0, 1, 1), 1.0)]).paragraphs() == ()


def test_columns_are_read_one_after_the_other_between_heading_and_folio():
    assert _texts(reversed(_two_column_page())) == [
        ["CHAPTER I"], ["L00", "L01", "L02"], ["L10", "L11", "L12"],
        ["R00", "R01", "R02"], ["R10", "R11", "R12"], ["7"]]


def test_a_tilted_scan_reads_the_same():
    """1.6 degrees closes a 60-pixel gutter over the page's height: the page is straightened
    before it is cut."""
    tilted = _two_column_page(math.radians(1.6))
    assert _texts(tilted) == _texts(_two_column_page())


def test_pieces_of_one_row_are_one_line():
    lines = [_line("serve the", 100, 100, 150), _line("soup", 262, 102, 60),
             _line("next line", 100, 100 + PITCH, 300)]
    assert _texts(lines) == [["serve the soup", "next line"]]


def test_an_indented_first_line_starts_a_paragraph_with_no_gap():
    lines = [_line("one", 100, 100, 400), _line("two", 100, 100 + PITCH, 300),
             _line("three", 140, 100 + 2 * PITCH, 360), _line("four", 100, 100 + 3 * PITCH)]
    assert _texts(lines) == [["one", "two"], ["three", "four"]]


def test_a_wider_gap_starts_a_paragraph():
    lines = [_line("one", 100, 100), _line("two", 100, 100 + PITCH),
             _line("three", 100, 100 + 2 * PITCH + 25), _line("four", 100, 100 + 3 * PITCH + 25)]
    assert _texts(lines) == [["one", "two"], ["three", "four"]]
