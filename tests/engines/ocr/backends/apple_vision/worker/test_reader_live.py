"""``AppleVisionReader`` for real, on a Mac: Apple's Vision in this engine's own environment (CI's
``OCR worker`` legs install its lock). Skipped everywhere else."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnia_infer.engines.ocr.backends.apple_vision.worker.reader import AppleVisionReader
from tests.engines.ocr.made_pages import MADE_PAGES, reads_in_order


@pytest.fixture(scope="module")
def reader():
    pytest.importorskip("Vision")
    loaded = AppleVisionReader("pp-ocrv6-small", Path("."))
    loaded.load()
    return loaded


@pytest.mark.parametrize("page", MADE_PAGES)
def test_a_page_reads_in_order_as_a_png_and_as_a_pdf(reader, page):
    reads_in_order(reader, page)
