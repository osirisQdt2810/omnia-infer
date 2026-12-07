"""Where a deployment's relative paths, state and downloads live: its HOME.

The home is ``--home`` or ``OMNIA_INFER_HOME`` where given, and otherwise the repository checkout
the package runs from.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

#: The repository checkout the package runs from (``src/omnia_infer/core/home/`` is four below).
ROOT = Path(__file__).resolve().parents[4]
#: The environment variable that names the home when ``--home`` does not.
HOME_ENV = "OMNIA_INFER_HOME"
#: The home of an installed package run without one: its own folder is inside site-packages.
INSTALLED_HOME = Path("~/.omnia-infer")


@dataclasses.dataclass(frozen=True)
class HomeResolver:
    """Decides the home, from what was given and what exists on this machine."""

    #: The checkout this package runs from; a home only when it holds ``pyproject.toml``.
    checkout: Path = ROOT
    #: An installed package's home.
    installed: Path = INSTALLED_HOME

    def resolve(self, explicit: str | Path | None = None) -> Path:
        """The folder a deployment's relative paths, state and downloads live under.

        ``explicit`` (``--home``) first, then ``OMNIA_INFER_HOME``. Otherwise the checkout this
        package runs from, as a hand-run checkout always did; an installed package, whose own
        folder is inside site-packages, falls back to ``~/.omnia-infer`` instead of writing
        there.
        """
        chosen = explicit or os.environ.get(HOME_ENV)
        if chosen:
            return Path(chosen).expanduser().resolve()
        if (self.checkout / "pyproject.toml").is_file():
            return self.checkout
        return self.installed.expanduser()


def resolve_home(explicit: str | Path | None = None) -> Path:
    """The home for ``explicit`` on this machine (see :meth:`HomeResolver.resolve`)."""
    return HomeResolver().resolve(explicit)
