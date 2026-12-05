"""``[managed]``: what was chosen for a managed home (``init``, ``PUT /setup``)."""

from __future__ import annotations

import dataclasses
from typing import Any

#: The modes a managed home runs in.
MODES = ("cpu", "gpu")


@dataclasses.dataclass(frozen=True)
class ManagedConfig:
    """A managed home's ``[managed]`` table: what was chosen for it (``init``, ``PUT /setup``).

    The ``[[models]]`` are rendered from it; it is what a re-``init`` keeps and what the
    capability report calls the selection.
    """

    #: ``cpu`` or ``gpu``.
    mode: str
    #: The pinned text model's id; "" for none.
    text: str = ""
    #: The pinned speech models' ids.
    stt: tuple[str, ...] = ()
    #: A server other people's work shares: devices are not this user's alone, and every model
    #: takes its turn on ONE device.
    shared: bool = False
    #: A llama-server of the operator's own (``init --llamacpp-binary``), run for every
    #: llama.cpp model instead of a prebuilt build; "" for the prebuilt one.
    llamacpp_binary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "text": self.text, "stt": list(self.stt),
                "shared": self.shared, "llamacpp_binary": self.llamacpp_binary}
