"""``[devices]``: which probe finds the devices, and how models share them."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class DevicesConfig:
    #: ``auto`` picks the first available probe by priority (nvidia, rocm, apple, cpu); ``vulkan``
    #: is only ever named, never picked.
    probe: str = "auto"
    #: Every model on ONE device: while any model holds one, the others start there or wait their
    #: turn, never on a second. Off, a model that does not fit beside the others takes a free one.
    single_device: bool = False
    #: Every device is this user's own (a desktop): the busy signals that protect other people
    #: on a shared server do not apply, and a device is free whenever it has the memory.
    exclusive: bool = False
