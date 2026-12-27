"""A page's layout from a reader's lines, in reading order (1.6, D51). Stdlib only.

    geometry.py       Box, Word, TextLine: what a reader returns
    reading_order.py  ReadingOrder: straighten, XY-cut, rows and paragraphs
    page.py           PageLayout: blocks, lines and words, and the plain text
"""

from omnia_infer.engines.ocr.worker.layout.geometry import Box, TextLine, Word
from omnia_infer.engines.ocr.worker.layout.page import PageLayout
from omnia_infer.engines.ocr.worker.layout.reading_order import ReadingOrder

__all__ = ["Box", "PageLayout", "ReadingOrder", "TextLine", "Word"]
