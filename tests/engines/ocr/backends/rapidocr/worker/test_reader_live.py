"""``RapidOcrReader`` for real, on this machine's processor: PP-OCRv6 in this engine's own
environment (CI's ``OCR worker`` legs install its lock).

Runs where the hidden, test-only ``OMNIA_INFER_OCR_MODEL_DIR`` names a folder holding the model's
pinned files (``omnia-infer models fetch pp-ocrv6-small`` writes them under
``<models>/ocr/pp-ocrv6-small``). Skipped everywhere else."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from omnia_infer.engines.ocr.backends.rapidocr.worker.reader import RapidOcrReader
from tests.engines.ocr.made_pages import MADE_PAGES, reads_in_order


@pytest.fixture(scope="module")
def reader():
    from omnia_infer.library.catalog.entries.weights import WEIGHTS

    pytest.importorskip("rapidocr")
    named = os.environ.get("OMNIA_INFER_OCR_MODEL_DIR", "")
    if not named:
        pytest.skip("OMNIA_INFER_OCR_MODEL_DIR names no model folder")
    folder = Path(named)
    for asset in WEIGHTS["pp-ocrv6-small/onnx"]:
        path = folder / asset.path
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != asset.sha256:
            pytest.fail(f"{path} is not the pinned {asset.path}")
    loaded = RapidOcrReader("pp-ocrv6-small", folder)
    loaded.load()
    return loaded


@pytest.mark.parametrize("page", MADE_PAGES)
def test_a_page_reads_in_order_as_a_png_and_as_a_pdf(reader, page):
    reads_in_order(reader, page)
