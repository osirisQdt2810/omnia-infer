"""``ReadingOrder``: a page's lines in the order a person reads them, cut into paragraphs (1.6,
D51).

A reader returns lines in whatever order its detector found them. This puts them in reading
order with a recursive XY-cut over the straightened page:

1. **Straighten.** The page's skew is the median slope of its long lines; every line's box is
   turned back by it about the page's centre, so a scan's two columns keep the gutter between
   them (a 1.6 degree tilt over a page's height closes a 40-pixel gutter otherwise).
2. **Cut.** A region is split at a vertical gap wider than a line is tall (a column gutter:
   left before right), else at its widest horizontal gap taller than half a line and than the
   page's usual line gap (a heading, a page number, a section: top before bottom), and each
   part is cut again; a region with no such gap is a leaf. Columns are preferred, so two
   columns whose paragraph gaps happen to line up are still read one column at a time.
3. **Rows and paragraphs.** In a leaf, pieces of one row (a detector that split a line) are
   joined left to right, and a new paragraph starts at a gap wider than the leaf's usual line
   gap by a third of a line, or at a first line indented by more than a line's height.

Stdlib only, and no reader in sight: it works on :class:`TextLine` values alone.
"""

from __future__ import annotations

import math
import statistics
from typing import Sequence

from omnia_infer.engines.ocr.worker.layout.geometry import Box, TextLine

#: A column gutter is at least this many line heights wide.
GUTTER = 1.0
#: A horizontal cut needs a gap at least this many line heights tall (and ``PARAGRAPH_GAP``
#: times the page's usual line gap).
SECTION_GAP = 0.5
#: A horizontal cut's gap is at least this many times the page's usual line gap.
PARAGRAPH_GAP = 1.6
#: In a leaf, a gap wider than its usual line gap by this many line heights starts a paragraph
#: (a scan's padded boxes may overlap: the usual gap can be below 0).
PARAGRAPH_SPACE = 0.3
#: A first line set in by at least this many line heights starts a paragraph.
INDENT = 1.0
#: Lines whose straightened boxes overlap by this share of the shorter one's height are one row.
SAME_ROW = 0.5


class ReadingOrder:
    """Orders one page's lines and groups them into paragraphs."""

    def __init__(self, lines: Sequence[TextLine]) -> None:
        self.lines = tuple(line for line in lines if line.words)
        #: The page's usual line height (straightened), the unit every threshold is in.
        self._height = 1.0
        #: The page's usual gap between a line and the next one below it in its column.
        self._line_gap = 0.0

    def paragraphs(self) -> tuple[tuple[TextLine, ...], ...]:
        """Every paragraph in reading order, each its lines top to bottom (pieces of a row
        joined)."""
        if not self.lines:
            return ()
        straight = self._straightened()
        self._height = statistics.median(box.height for box in straight.values()) or 1.0
        self._line_gap = self._usual_line_gap(list(straight.values()))
        paragraphs: list[tuple[TextLine, ...]] = []
        for leaf in self._cut(list(self.lines), straight):
            paragraphs += self._leaf_paragraphs(leaf, straight)
        return tuple(paragraphs)

    # --- 1. straighten --------------------------------------------------------------------
    def _skew(self) -> float:
        """The median slope of lines at least four times as wide as they are tall (a short word's
        slope says little); 0 when there is none."""
        slopes = [line.angle for line in self.lines if line.box.width >= 4 * line.box.height]
        return statistics.median(slopes) if slopes else 0.0

    def _straightened(self) -> dict[int, Box]:
        page = Box.union(line.box for line in self.lines)
        cx, cy = (page.x0 + page.x1) / 2, (page.y0 + page.y1) / 2
        skew = self._skew()
        if abs(skew) < math.radians(0.05):
            return {id(line): line.box for line in self.lines}
        return {id(line): line.straightened(-skew, cx, cy) for line in self.lines}

    @staticmethod
    def _usual_line_gap(boxes: list[Box]) -> float:
        """The median gap from each line to the next line of its column (the nearest one whose
        top is below its middle and that it overlaps sideways; a scan's padded boxes may
        overlap, a gap below 0); 0 when no line has one."""
        gaps = []
        for box in boxes:
            below = [other.y0 - box.y1 for other in boxes
                     if other.y0 >= (box.y0 + box.y1) / 2
                     and min(other.x1, box.x1) > max(other.x0, box.x0)]
            if below:
                gaps.append(min(below))
        return max(0.0, statistics.median(gaps)) if gaps else 0.0

    # --- 2. cut ---------------------------------------------------------------------------
    def _cut(self, lines: list[TextLine], straight: dict[int, Box]) -> list[list[TextLine]]:
        if len(lines) < 2:
            return [lines]
        for vertical in (True, False):
            at = self._widest_gap(lines, straight, vertical)
            if at is not None:
                first = [ln for ln in lines if self._centre(straight[id(ln)], vertical) < at]
                rest = [ln for ln in lines if self._centre(straight[id(ln)], vertical) >= at]
                if first and rest:
                    return self._cut(first, straight) + self._cut(rest, straight)
        return [lines]

    def _widest_gap(self, lines: list[TextLine], straight: dict[int, Box],
                    vertical: bool) -> "float | None":
        """The middle of the widest gap in the lines' projection (on x for a vertical cut, on y
        for a horizontal one) wide enough to cut at; None when there is none."""
        spans = sorted((b.x0, b.x1) if vertical else (b.y0, b.y1)
                       for b in (straight[id(line)] for line in lines))
        gaps: list[tuple[float, float]] = []
        end = spans[0][1]
        for start, stop in spans[1:]:
            if start > end:
                gaps.append((end, start))
            end = max(end, stop)
        if not gaps:
            return None
        least = GUTTER * self._height
        if not vertical:  # wider than half a line, and than the page's usual line gap
            least = max(SECTION_GAP * self._height, PARAGRAPH_GAP * self._line_gap)
        best = max(gaps, key=lambda gap: gap[1] - gap[0])
        return (best[0] + best[1]) / 2 if best[1] - best[0] >= least else None

    @staticmethod
    def _centre(box: Box, vertical: bool) -> float:
        return (box.x0 + box.x1) / 2 if vertical else (box.y0 + box.y1) / 2

    # --- 3. rows and paragraphs -----------------------------------------------------------
    def _leaf_paragraphs(self, leaf: list[TextLine], straight: dict[int, Box]
                         ) -> list[tuple[TextLine, ...]]:
        rows = self._rows(leaf, straight)
        boxes = [Box.union(straight[id(piece)] for piece in row) for row in rows]
        lines = [TextLine.joined(row) for row in rows]
        gaps = [b.y0 - a.y1 for a, b in zip(boxes, boxes[1:], strict=False)]
        usual = statistics.median(gaps) if gaps else 0.0
        breaking = usual + PARAGRAPH_SPACE * self._height
        left = min(box.x0 for box in boxes)
        paragraphs: list[list[TextLine]] = [[lines[0]]]
        for index in range(1, len(lines)):
            indented = (boxes[index].x0 - left >= INDENT * self._height
                        and boxes[index - 1].x0 - left < INDENT * self._height)
            if gaps[index - 1] > breaking or indented:
                paragraphs.append([])
            paragraphs[-1].append(lines[index])
        return [tuple(paragraph) for paragraph in paragraphs]

    @staticmethod
    def _rows(leaf: list[TextLine], straight: dict[int, Box]) -> list[list[TextLine]]:
        """The leaf's lines top to bottom, those sharing a row together."""
        rows: list[list[TextLine]] = []
        for line in sorted(leaf, key=lambda ln: (straight[id(ln)].y0, straight[id(ln)].x0)):
            box = straight[id(line)]
            if rows:
                last = Box.union(straight[id(piece)] for piece in rows[-1])
                overlap = min(box.y1, last.y1) - max(box.y0, last.y0)
                if overlap >= SAME_ROW * min(box.height, last.height):
                    rows[-1].append(line)
                    continue
            rows.append([line])
        return rows
