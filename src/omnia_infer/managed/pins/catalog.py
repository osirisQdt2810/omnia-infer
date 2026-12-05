"""The models a managed install offers, each pinned by repository commit, size and SHA-256, and
which of them to recommend in each mode.

One rule for every kind of model (text, speech recognition):

* Every model runs in both modes, so every pin of a kind is listed in both.
* Each pin says, per mode, the memory it needs there and whether it is fast enough there to
  recommend (:class:`ModeFit`): a 26B text model or Whisper large runs on a CPU, too slowly to
  offer as a choice.
* In a mode, a model is *recommended* when it is viable there and does not overflow the memory
  the mode has to spare (:class:`ModeBudget`), beside what else runs on the same device. Several
  can be. Exactly one is the *default*: the first recommended one in the mode's order of
  preference, else the smallest.

The pins themselves live in :mod:`text_models` and :mod:`speech_models` (every entry's licence is
checked before it is added); the orders of preference are planning choices until a measured
evaluation sets them.
"""

from __future__ import annotations

import dataclasses
from typing import Mapping, Optional, Sequence

from omnia_infer.managed.pins.asset import PinnedAsset

MODES = ("cpu", "gpu")
#: The kinds of model the catalog offers: text (llama.cpp) and speech recognition (Whisper).
KINDS = ("text", "stt")


@dataclasses.dataclass(frozen=True)
class ModeFit:
    """What a model takes in one mode."""

    #: Memory it needs to run there: RAM on the CPU, the device's memory on a GPU.
    needs_mib: int
    #: False: it runs there, but too slowly to recommend.
    viable: bool = True


@dataclasses.dataclass(frozen=True)
class ModeBudget:
    """The memory one kind of model has to spare in one mode, and where it runs there."""

    #: ``cpu`` or ``gpu``: a speech model in GPU mode runs on the CPU off CUDA.
    runs_on: str
    #: None when it cannot be known (a Vulkan GPU says nothing about its memory).
    mib: Optional[int]


@dataclasses.dataclass(frozen=True, eq=False)
class ModelPin:
    """One downloadable model, and what it takes to run in each mode."""

    #: What clients send as ``model``, and its engine's alias.
    id: str
    #: ``text`` or ``stt``.
    kind: str
    #: The engine that serves it: ``llamacpp`` or ``faster_whisper``.
    engine: str
    licence: str
    #: Every file of the model: one GGUF, or a Whisper model's several.
    assets: tuple[PinnedAsset, ...]
    #: Per place it runs (``cpu``, ``gpu``), what it takes there.
    fit: Mapping[str, ModeFit]
    #: ``en`` for an English-only model, ``multilingual``; "" for a text model.
    language: str = ""
    #: Extra ``llama-server`` arguments it always runs with.
    server_args: tuple[str, ...] = ()

    @property
    def size(self) -> int:
        """Bytes it downloads."""
        return sum(asset.size for asset in self.assets)

    @property
    def size_mb(self) -> int:
        return round(self.size / 1_000_000)

    def needs(self, runs_on: str) -> ModeFit:
        """What it takes on ``runs_on`` (``cpu`` or ``gpu``)."""
        return self.fit[runs_on]


class ModelCatalog:
    """The pinned models, and the choice among them for a mode and a memory budget."""

    def __init__(self, models: Optional[Sequence[ModelPin]] = None,
                 preference: Optional[Mapping[tuple[str, str], Sequence[str]]] = None,
                 legacy: Optional[Mapping[str, Sequence[str]]] = None) -> None:
        """``legacy``: per mode, the only text models 0.3's listing may recommend, in its
        order (by default 0.3's own); None of them fitting, the smallest."""
        if models is None or preference is None or legacy is None:
            from omnia_infer.managed.pins.speech_models import SPEECH_MODELS, SPEECH_PREFERENCE
            from omnia_infer.managed.pins.text_models import (
                LEGACY_PREFERENCE,
                TEXT_MODELS,
                TEXT_PREFERENCE,
            )

            models = models if models is not None else (*TEXT_MODELS, *SPEECH_MODELS)
            preference = preference if preference is not None else {
                **TEXT_PREFERENCE, **SPEECH_PREFERENCE}
            legacy = legacy if legacy is not None else LEGACY_PREFERENCE
        self._models = {m.id: m for m in models}
        self._preference = {key: tuple(ids) for key, ids in preference.items()}
        self._legacy = {mode: tuple(ids) for mode, ids in legacy.items()}

    def get(self, model_id: str) -> ModelPin:
        try:
            return self._models[model_id]
        except KeyError:
            raise KeyError(f"no pinned model {model_id!r}; known: "
                           f"{', '.join(sorted(self._models))}") from None

    def models(self) -> list[ModelPin]:
        return list(self._models.values())

    def of_kind(self, kind: str) -> list[ModelPin]:
        return [m for m in self._models.values() if m.kind == kind]

    def ordered(self, kind: str, mode: str) -> list[ModelPin]:
        """Every pin of ``kind``: the mode's preferred ones in order, then the rest, smallest
        first."""
        preferred = [self._models[i] for i in self._preference.get((kind, mode), ())
                     if i in self._models]
        rest = sorted((m for m in self.of_kind(kind) if m not in preferred),
                      key=lambda m: m.needs(mode).needs_mib)
        return preferred + rest

    # --- the rule ------------------------------------------------------------------------------
    @staticmethod
    def fits(pin: ModelPin, budget: ModeBudget, beside_mib: int = 0) -> Optional[bool]:
        """Whether ``pin`` fits ``budget`` beside ``beside_mib`` already there; None when the
        budget is unknown."""
        if budget.mib is None:
            return None
        return pin.needs(budget.runs_on).needs_mib <= budget.mib - beside_mib

    def recommended(self, pin: ModelPin, budget: ModeBudget, beside_mib: int = 0) -> bool:
        """Viable where it runs, and not known to overflow the budget."""
        return pin.needs(budget.runs_on).viable and self.fits(pin, budget, beside_mib) is not False

    def default(self, kind: str, mode: str, budget: ModeBudget,
                beside_mib: int = 0) -> Optional[ModelPin]:
        """The one model to start with: the first recommended in the order for where it runs
        (a speech model on the CPU in GPU mode follows the CPU's). With the memory unknown, or
        nothing recommended, the smallest (viable, where one is)."""
        ordered = self.ordered(kind, budget.runs_on)
        if not ordered:
            return None
        if budget.mib is not None:
            for pin in ordered:
                if self.recommended(pin, budget, beside_mib):
                    return pin
        viable = [p for p in ordered if p.needs(budget.runs_on).viable] or ordered
        return min(viable, key=lambda p: p.needs(budget.runs_on).needs_mib)

    def entries(self, kind: str, mode: str, budget: ModeBudget, beside_mib: int = 0,
                present: frozenset[str] = frozenset(), *,
                usable: bool = True) -> list[dict]:
        """The capability report's ``models[kind][mode]``: every pin of ``kind``.

        ``usable`` False (its engine is not installed) lists them all as not recommended.
        """
        chosen = self.default(kind, mode, budget, beside_mib)
        out = []
        for pin in self.ordered(kind, budget.runs_on):
            fit = pin.needs(budget.runs_on)
            out.append({
                "id": pin.id, "kind": pin.kind, "engine": pin.engine, "size_mb": pin.size_mb,
                "needs_mib": fit.needs_mib, "runs_on": budget.runs_on,
                "fits": self.fits(pin, budget, beside_mib), "viable": fit.viable,
                "recommended": usable and self.recommended(pin, budget, beside_mib),
                "default": pin is chosen, "present": pin.id in present,
                "licence": pin.licence, "language": pin.language,
            })
        return out

    def legacy_listing(self, mode: str, budget_mib: Optional[int]) -> list[dict]:
        """0.3's ``recommended_models[mode]``, unchanged in shape and in what it recommends: the
        text pins viable in ``mode``, ``recommended`` chosen as 0.3 chose it, among 0.3's models
        only (a 0.3 client that fetches the recommended model never gets a 17 GB surprise)."""
        budget = ModeBudget(mode, budget_mib or None)
        viable = [p for p in self.ordered("text", mode) if p.needs(mode).viable]
        legacy = [self._models[i] for i in self._legacy.get(mode, ()) if i in self._models]
        fitting = [p for p in legacy if budget.mib and self.fits(p, budget)]
        pool = legacy or viable
        chosen = fitting[0] if fitting else (
            min(pool, key=lambda p: p.needs(mode).needs_mib) if pool else None)
        return [{"id": p.id, "size_mb": p.size_mb, "needs_mib": p.needs(mode).needs_mib,
                 "fits": self.fits(p, budget), "licence": p.licence,
                 "recommended": p is chosen} for p in viable]
