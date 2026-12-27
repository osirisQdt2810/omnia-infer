"""``Box``, ``Word``, ``TextLine``: the values a reader returns."""

from __future__ import annotations

import math

import pytest

from omnia_infer.engines.ocr.worker.layout.geometry import Box, TextLine, Word


def _line(text: str, box: Box, confidence: float = 1.0, quad=()) -> TextLine:
    return TextLine(tuple(Word(part, box, confidence) for part in text.split()), box,
                    confidence, quad)


class TestBox:
    def test_around_holds_every_point(self):
        assert Box.around([(3, 9), (1, 2), (7, 4)]) == Box(1, 2, 7, 9)

    def test_union_and_size(self):
        box = Box.union([Box(0, 0, 2, 2), Box(5, 1, 6, 8)])
        assert (box, box.width, box.height) == (Box(0, 0, 6, 8), 6, 8)

    def test_as_list_rounds_to_pixels(self):
        assert Box(0.4, 1.6, 9.5, 10.49).as_list() == [0, 2, 10, 10]


class TestTextLine:
    def test_text_joins_its_words(self):
        assert _line("serve the soup", Box(0, 0, 9, 1)).text == "serve the soup"

    def test_its_corners_are_its_box_s_without_a_quad(self):
        line = _line("a", Box(1, 2, 3, 4))
        assert line.corners == ((1, 2), (3, 2), (3, 4), (1, 4)) and line.angle == 0.0

    def test_its_slope_is_its_top_edge_s(self):
        line = _line("a", Box(0, 0, 100, 20), quad=((0, 10), (100, 0), (100, 20), (0, 30)))
        assert line.angle == pytest.approx(math.atan2(-10, 100))

    def test_turning_it_back_by_its_slope_gives_a_tight_box(self):
        angle = math.radians(2)
        quad = ((0.0, 0.0), (100 * math.cos(angle), 100 * math.sin(angle)),
                (100 * math.cos(angle) - 10 * math.sin(angle),
                 100 * math.sin(angle) + 10 * math.cos(angle)),
                (-10 * math.sin(angle), 10 * math.cos(angle)))
        line = _line("a", Box.around(quad), quad=quad)
        straight = line.straightened(-line.angle, 0.0, 0.0)
        assert straight.height == pytest.approx(10.0) and straight.width == pytest.approx(100.0)
        assert line.box.height > 13

    def test_pieces_of_a_row_join_left_to_right(self):
        left, right = _line("serve the", Box(0, 0, 50, 10), 0.5), _line("soup", Box(60, 0, 90,
                                                                                    10), 1.0)
        joined = TextLine.joined([right, left])
        assert joined.text == "serve the soup" and joined.box == Box(0, 0, 90, 10)
        # 9 characters at 0.5 and 4 at 1.0.
        assert joined.confidence == pytest.approx((9 * 0.5 + 4 * 1.0) / 13)

    def test_one_piece_is_itself(self):
        line = _line("soup", Box(0, 0, 1, 1))
        assert TextLine.joined([line]) is line

    def test_no_line_has_no_confidence(self):
        assert TextLine.mean_confidence([]) == 0.0
