"""``tinyasr``: what the gateway knows of it: Telegram's TinyASR, 30 to 40 MB a model, on a
processor (D55). An extra choice for whole sentences: on a single word it often hears nothing, and
Whisper is the better one."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.stt.backends.tinyasr.options import TinyAsrOptions
from omnia_infer.engines.stt.base import SpeechToTextEngine


@register_engine("tinyasr")
class TinyAsrEngine(SpeechToTextEngine):
    label: ClassVar[str] = "TinyASR"
    worker: ClassVar[str] = "TinyAsrRecogniser"
    Options = TinyAsrOptions
    #: One a wheel (``native/rust/tinyasr``, on the GitHub release of its tag): a lock names it.
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "tinyasr", download_mib=40,
                             pattern=PlatformPattern("macos", "arm64")),
        PlatformBuild.locked(Mode.CPU, "tinyasr", download_mib=50,
                             pattern=PlatformPattern("linux", "x86_64")),
        PlatformBuild.locked(Mode.CPU, "tinyasr", download_mib=45,
                             pattern=PlatformPattern("windows", "x86_64")),
    )
