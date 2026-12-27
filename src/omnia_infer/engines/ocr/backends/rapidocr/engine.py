"""``rapidocr``: what the gateway knows of it. A Mac fetches PP-OCRv6's two files too (25 MB),
though Apple's reader needs none: they are what reads there when Vision cannot."""

from __future__ import annotations

from typing import Any, ClassVar

from omnia_infer import envs
from omnia_infer.client.schemas.values import Mode
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.ocr.base import OcrEngine


@register_engine("rapidocr")
class RapidOcrEngine(OcrEngine):
    label: ClassVar[str] = "text recognition"
    worker: ClassVar[str] = "MachineReader"
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "rapidocr", download_mib=110),
    )

    def worker_settings(self, model, device) -> dict[str, Any]:
        return {**super().worker_settings(model, device), "reader": envs.OMNIA_INFER_OCR_READER}
