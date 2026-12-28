"""``apple_vision``: what the gateway knows of it: Apple's Vision framework, on a Mac. Nothing to
fetch, since macOS brings the model; several times faster than PP-OCRv6 on the processor at about
the same accuracy on a scanned page, and it keeps Vietnamese diacritics
(``scripts/bench/ocr_engines.py``)."""

from __future__ import annotations

from typing import ClassVar, Mapping

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.ocr.base import OcrEngine


@register_engine("apple_vision")
class AppleVisionEngine(OcrEngine):
    label: ClassVar[str] = "Apple Vision"
    worker: ClassVar[str] = "AppleVisionReader"
    native: ClassVar[bool] = True
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "apple_vision", download_mib=11,
                             pattern=PlatformPattern("macos", "arm64")),
    )
    must_import: ClassVar[tuple[str, ...]] = ("Vision", "Quartz")
    #: 1.6 to 1.7.2: a second reader inside that engine, whose environment on a Mac holds both.
    was_part_of: ClassVar[Mapping[str, tuple[str, ...]]] = {
        "rapidocr": ("7ca468c3d5e69e056c851e778232084644a7a2963a36bd533bab83100f837d0c",)}
