"""``tinyasr``: what the gateway knows of it: Telegram's TinyASR, 30 to 40 MB a model, on a
processor (D55). An extra choice for whole sentences: on a single word it often hears nothing, and
Whisper is the better one."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.stt.backends.tinyasr.options import TinyAsrOptions
from omnia_infer.engines.stt.base import SpeechToTextEngine


@register_engine("tinyasr")
class TinyAsrEngine(SpeechToTextEngine):
    label: ClassVar[str] = "TinyASR"
    worker: ClassVar[str] = "TinyAsrRecogniser"
    Options = TinyAsrOptions
    #: None before its wheel (``native/rust/tinyasr``) is on PyPI: a lock pins published files.
    #: Then one a lock: a processor on macOS arm64, Linux x86_64 and Windows x86_64.
    builds: ClassVar[tuple[PlatformBuild, ...]] = ()
