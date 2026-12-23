"""Text recognition (1.6, D51): PP-OCRv6 small, RapidOCR's ONNX exports, read on a CPU; on
macOS the worker reads with Apple's Vision instead (``OMNIA_INFER_OCR_READER``), the faster of
the two there at about the same accuracy (``scripts/bench/ocr_engines.py``), and the model's
files are its fallback."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.inference.catalog.entries.weights import WEIGHTS
from omnia_infer.inference.catalog.models import ModeFit, ModelSpec, ModelVariant

OCR_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="pp-ocrv6-small", kind=Kind.OCR, name="PP-OCRv6", licence="Apache-2.0",
        language="en", family="PP-OCR",
        variants=(ModelVariant(
            engine="rapidocr", modes=(Mode.CPU,),
            assets=WEIGHTS["pp-ocrv6-small/onnx"],
            # PP-OCRv6 peaked at 873 MiB resident reading 200 dpi pages on an M4 (Vision: 255),
            # x 1.15, rounded up.
            fit={Mode.CPU: ModeFit(1000)}),),
    ),
)
