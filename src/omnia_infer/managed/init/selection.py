"""What a managed home serves: the pinned models chosen for it, each in its own mode."""

from __future__ import annotations

import dataclasses
from typing import Any, Optional, Sequence, Union

from omnia_infer.config import ManagedConfig, ModelChoice

#: A model as a change names it: an id (taking the mode the change implies), or a choice.
Entry = Union[str, ModelChoice]


@dataclasses.dataclass(frozen=True)
class Selection:
    """What a managed home serves: a text model and speech models, each in its own mode."""

    text: Optional[ModelChoice] = None
    stt: tuple[ModelChoice, ...] = ()
    #: The mode of a selection with no model: what ``init --mode`` chose before any model was.
    #: Written as the devices' probe, and reported as 0.4's ``mode``.
    idle_mode: str = "cpu"

    @classmethod
    def of_mode(cls, mode: str, text: str = "", stt: Sequence[str] = ()) -> Selection:
        """0.4's selection: every model in one ``mode``."""
        return cls(ModelChoice(text, mode) if text else None,
                   tuple(ModelChoice(model, mode) for model in dict.fromkeys(stt)), mode)

    @classmethod
    def of(cls, managed: ManagedConfig, idle_mode: str) -> Selection:
        """``managed``'s selection; ``idle_mode`` is the mode of the home's devices."""
        return cls(managed.text, managed.stt, idle_mode or "cpu")

    @property
    def choices(self) -> list[tuple[str, ModelChoice]]:
        """Every chosen model with its kind: the text model first."""
        return ([("text", self.text)] if self.text else []) + [("stt", c) for c in self.stt]

    @property
    def mode(self) -> str:
        """0.4's one mode: ``gpu`` when any model runs in GPU mode, ``cpu`` when every one runs
        on the CPU, and :attr:`idle_mode` when none is chosen."""
        modes = {choice.mode for _kind, choice in self.choices}
        return "gpu" if "gpu" in modes else ("cpu" if modes else self.idle_mode)

    def modes(self) -> list[tuple[str, str]]:
        """Each mode it runs in, with the kind of model chosen in it: every model's, then the
        selection's own ("" for the kind), which is all there is with no model."""
        return [*((kind, choice.mode) for kind, choice in self.choices), ("", self.mode)]

    def managed(self, **rest: Any) -> ManagedConfig:
        """The ``[managed]`` table for this selection (``rest``: shared, llamacpp_binary)."""
        return ManagedConfig(self.text, self.stt, **rest)

    def changed(self, *, mode: Optional[str] = None, text: Optional[Entry] = None,
                stt: Optional[Sequence[Entry]] = None) -> Selection:
        """This selection with a change applied, as ``init`` and ``PUT /setup`` take one.

        Args:
            mode: 0.4's one mode: every model kept moves to it, and every model named by id
                alone runs in it. None changes no model's mode.
            text: None keeps the text model, "" clears it; an id takes ``mode``, or the mode
                the text model had, or :attr:`mode`; a :class:`ModelChoice` is taken as it is.
            stt: None keeps the speech models, ``[]`` clears them; each entry as ``text``'s,
                an id taking the mode that model had, or the first speech model's.

        Raises:
            ValueError: the same speech model chosen twice, in two modes.
        """
        base = self if mode is None else self._moved_to(mode)
        if text is None:
            new_text = base.text
        elif text == "":
            new_text = None
        else:
            new_text = self._choice(text, mode, base.text.mode if base.text else base.mode)
        new_stt = base.stt if stt is None else self._speech(base, stt, mode)
        return Selection(new_text, new_stt, mode or self.idle_mode)

    def to_dict(self) -> dict[str, Any]:
        """As a setup job's ``request`` shows it: 0.4's ``mode``, ``text`` and ``stt``, and
        each model with its mode in ``choices``."""
        return {"mode": self.mode, "text": self.text.model if self.text else "",
                "stt": [c.model for c in self.stt],
                "choices": {"text": self.text.to_dict() if self.text else None,
                            "stt": [c.to_dict() for c in self.stt]}}

    # --- the parts -----------------------------------------------------------------------------
    def _moved_to(self, mode: str) -> Selection:
        def moved(choice: ModelChoice) -> ModelChoice:
            return dataclasses.replace(choice, mode=mode)

        return Selection(moved(self.text) if self.text else None,
                         tuple(moved(c) for c in self.stt), mode)

    @staticmethod
    def _choice(entry: Entry, mode: Optional[str], kept: str) -> ModelChoice:
        if isinstance(entry, ModelChoice):
            return entry
        return ModelChoice(entry, mode or kept)

    def _speech(self, base: Selection, entries: Sequence[Entry],
                mode: Optional[str]) -> tuple[ModelChoice, ...]:
        had = {c.model: c.mode for c in base.stt}
        kept = base.stt[0].mode if base.stt else base.mode
        chosen: dict[str, ModelChoice] = {}
        for entry in entries:
            model = entry.model if isinstance(entry, ModelChoice) else entry
            choice = self._choice(entry, mode, had.get(model, kept))
            if model in chosen and chosen[model] != choice:
                raise ValueError(f"speech model {model!r} is chosen twice, in "
                                 f"{chosen[model].mode} and {choice.mode} mode")
            chosen[model] = choice
        return tuple(chosen.values())
