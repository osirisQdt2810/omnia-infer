"""``Requirement``: one thing an engine's environment needs installed."""

from __future__ import annotations

import abc


class Requirement(abc.ABC):
    """A value object: what is needed, never how to fetch it (that is ``install/``'s job)."""

    @property
    @abc.abstractmethod
    def size_mib(self) -> int:
        """What it downloads, for the size shown before Install/Prepare."""

    @abc.abstractmethod
    def describe(self) -> str:
        """One short, learner-facing line (the ⓘ on a Prepare step): "the runtime", "GPU
        libraries"; never an engine or package name (D6)."""
