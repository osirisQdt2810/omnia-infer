"""Text recognition (1.6, D51). A Mac reads with Apple's Vision, which macOS brings: nothing to
fetch, and the faster of the two there at about the same accuracy
(``scripts/bench/ocr_engines.py``). Every other machine, and a Mac where Vision cannot run, reads
with PP-OCRv6 small, RapidOCR's ONNX exports, on its processor."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.library.catalog.entries.weights import WEIGHTS
from omnia_infer.library.catalog.models import ModeFit, ModelSpec, ModelVariant

OCR_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="pp-ocrv6-small", kind=Kind.OCR, name="PP-OCRv6", licence="Apache-2.0",
        language="en", family="PP-OCR",
        variants=(
            # Peak resident memory reading 200 dpi pages on an M4, x 1.15, rounded up: 255 MiB
            # with Vision, 873 with PP-OCRv6.
            ModelVariant(engine="apple_vision", modes=(Mode.CPU,), fit={Mode.CPU: ModeFit(300)}),
            ModelVariant(engine="rapidocr", modes=(Mode.CPU,),
                         assets=WEIGHTS["pp-ocrv6-small/onnx"], fit={Mode.CPU: ModeFit(1000)}),
        ),
    ),
)
