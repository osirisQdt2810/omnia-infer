"""What a managed home serves: a mode, and the pinned models chosen for it."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class Selection:
    """What a managed home serves: a mode, and the pinned models chosen for it."""

    mode: str
    text: str = ""
    stt: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "text": self.text, "stt": list(self.stt)}
