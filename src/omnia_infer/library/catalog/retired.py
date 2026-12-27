"""``RETIRED``: a model or an engine that an older version had, and what to use now. A config, a
request or a script may still name one: whoever meets a name it does not know looks here first."""

from __future__ import annotations

from typing import Mapping

_VIET_TTS = ("VietTTS is gone since 1.8: its package can no longer be installed. "
             "Use vieneu-tts-v3-turbo for Vietnamese")

RETIRED: Mapping[str, str] = {"viet-tts": _VIET_TTS, "viet_tts": _VIET_TTS}
