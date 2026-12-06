"""``[managed]``: what was chosen for a managed home (``init``, ``PUT /setup``).

Since 0.5 each chosen model has its own mode, under ``[managed.selection]``::

    [managed]
    shared = true
    [managed.selection]
    text = {model = "gemma-4-26b-a4b-it", mode = "gpu"}
    stt = [{model = "whisper-large-v3-turbo", mode = "cpu"}]

0.4 wrote one ``mode`` for every model (``mode``, ``text``, ``stt`` in ``[managed]``): that is
read as the same models, each in that mode, and written in the new shape on the next save.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Optional

#: The modes a managed model runs in.
MODES = ("cpu", "gpu")


@dataclasses.dataclass(frozen=True)
class ModelChoice:
    """One chosen model, and the mode it runs in."""

    model: str
    #: ``cpu`` or ``gpu``.
    mode: str

    def to_dict(self) -> dict[str, str]:
        return {"model": self.model, "mode": self.mode}


@dataclasses.dataclass(frozen=True)
class ManagedConfig:
    """A managed home's ``[managed]`` table: what was chosen for it (``init``, ``PUT /setup``).

    The ``[[models]]`` are rendered from it; it is what a re-``init`` keeps and what the
    capability report calls the selection.
    """

    #: The text model and its mode; None for none.
    text: Optional[ModelChoice] = None
    #: The speech models, each with its mode.
    stt: tuple[ModelChoice, ...] = ()
    #: A server other people's work shares: devices are not this user's alone, and the models
    #: on one kind of device take their turns on ONE of them.
    shared: bool = False
    #: A llama-server of the operator's own (``init --llamacpp-binary``), run for every
    #: llama.cpp model instead of a prebuilt build; "" for the prebuilt one.
    llamacpp_binary: str = ""

    @classmethod
    def of_mode(cls, mode: str, text: str = "", stt: tuple[str, ...] = (),
                **rest: Any) -> ManagedConfig:
        """0.4's selection: every model in one ``mode``."""
        return cls(ModelChoice(text, mode) if text else None,
                   tuple(ModelChoice(model, mode) for model in stt), **rest)

    @property
    def choices(self) -> list[tuple[str, ModelChoice]]:
        """Every chosen model with its kind: the text model first."""
        return ([("text", self.text)] if self.text else []) + [("stt", c) for c in self.stt]

    @property
    def mode(self) -> str:
        """0.4's one mode for the whole selection: ``gpu`` when any model runs in GPU mode,
        ``cpu`` when every one runs on the CPU, "" when none is chosen (the home's devices
        then say)."""
        modes = {choice.mode for _kind, choice in self.choices}
        return "gpu" if "gpu" in modes else ("cpu" if modes else "")

    def selection_table(self) -> dict[str, Any]:
        """``[managed.selection]`` as written: TOML has no null, so no text model is no key."""
        table: dict[str, Any] = {"text": self.text.to_dict()} if self.text else {}
        table["stt"] = [choice.to_dict() for choice in self.stt]
        return table

    def to_dict(self) -> dict[str, Any]:
        """The ``[managed]`` table as written: ``llamacpp_binary`` only when one is set."""
        out: dict[str, Any] = {"shared": self.shared}
        if self.llamacpp_binary:
            out["llamacpp_binary"] = self.llamacpp_binary
        out["selection"] = self.selection_table()
        return out
