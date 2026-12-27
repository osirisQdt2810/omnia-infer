"""What a viet-tts model may set."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class VietTtsOptions:
    #: The voice of a request that names none.
    voice: str = "nu-nhe-nhang"
