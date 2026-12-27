"""``rapidocr``: what the gateway knows of it: PP-OCRv6 on ONNX Runtime, on any processor."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.ocr.base import OcrEngine


@register_engine("rapidocr")
class RapidOcrEngine(OcrEngine):
    label: ClassVar[str] = "text recognition"
    worker: ClassVar[str] = "RapidOcrReader"
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "rapidocr", download_mib=110),
    )
