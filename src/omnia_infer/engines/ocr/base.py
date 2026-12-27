"""``OcrEngine``: what every engine of this kind offers the gateway. A page in, its text out."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Kind
from omnia_infer.engines.base import Engine


class OcrEngine(Engine):
    """Text read off a page image, with its layout (1.6, D51)."""

    kind: ClassVar[Kind] = Kind.OCR
    ocr_path: ClassVar[str] = "/v1/ocr"
