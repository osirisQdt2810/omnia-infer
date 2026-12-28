"""``PageLayout``: the reply's ``blocks`` and its plain ``text``."""

from __future__ import annotations

from omnia_infer.engines.ocr.worker.layout.geometry import Box, TextLine, Word
from omnia_infer.engines.ocr.worker.layout.page import PageLayout


def _line(text: str, y: float, confidence: float = 0.9) -> TextLine:
    words, x = [], 100.0
    for part in text.split():
        words.append(Word(part, Box(x, y, x + 10 * len(part), y + 20), confidence))
        x += 10 * len(part) + 8
    return TextLine(tuple(words), Box.union(w.box for w in words), confidence)


def test_the_text_keeps_lines_and_puts_a_blank_line_between_paragraphs():
    layout = PageLayout([[_line("It is a truth", 0), _line("universally known.", 30)],
                         [_line("However little", 90)]])
    assert layout.text == "It is a truth\nuniversally known.\n\nHowever little"


def test_each_block_has_its_box_confidence_lines_and_words():
    layout = PageLayout([[_line("It is", 0, 0.5), _line("a truth", 30, 1.0)], []])
    blocks = layout.blocks()
    assert len(blocks) == 1
    block = blocks[0]
    assert block["bbox"] == [100, 0, 168, 50]
    assert block["confidence"] == round((5 * 0.5 + 7 * 1.0) / 12, 4)
    assert [line["text"] for line in block["lines"]] == ["It is", "a truth"]
    assert block["lines"][0]["words"][1] == {"text": "is", "bbox": [128, 0, 148, 20],
                                             "confidence": 0.5}


def test_a_confidence_stays_within_0_and_1():
    line = _line("odd", 0, 1.7)
    assert PageLayout([[line]]).blocks()[0]["lines"][0]["confidence"] == 1.0


def test_of_puts_a_reader_s_lines_in_reading_order():
    layout = PageLayout.of([_line("second", 30), _line("first", 0)])
    assert layout.text == "first\nsecond"
