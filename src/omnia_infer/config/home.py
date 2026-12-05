"""Where a deployment's relative paths, state and downloads live: its HOME.

The home is ``--home`` or ``OMNIA_INFER_HOME`` where given (``OMNIA_LLM_HOME``, the 0.3 name, is
still read), and otherwise the repository checkout the package runs from.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

#: The repository checkout the package runs from (``src/omnia_infer/config/`` is three below).
ROOT = Path(__file__).resolve().parents[3]
#: The environment variable that names the home when ``--home`` does not.
HOME_ENV = "OMNIA_INFER_HOME"
#: What 0.3 (omnia-llm) called it: still read, so a deployed unit file keeps its home.
LEGACY_HOME_ENV = "OMNIA_LLM_HOME"
#: The home of an installed package run without one: its own folder is inside site-packages.
INSTALLED_HOME = Path("~/.omnia-infer")
#: Where 0.3 kept that home: used while it exists and the new one does not.
LEGACY_INSTALLED_HOME = Path("~/.omnia-llm")


@dataclasses.dataclass(frozen=True)
class HomeResolver:
    """Decides the home, from what was given and what exists on this machine."""

    #: The checkout this package runs from; a home only when it holds ``pyproject.toml``.
    checkout: Path = ROOT
    #: An installed package's home, and 0.3's, used while only it exists.
    installed: Path = INSTALLED_HOME
    legacy_installed: Path = LEGACY_INSTALLED_HOME

    def resolve(self, explicit: str | Path | None = None) -> Path:
        """The folder a deployment's relative paths, state and downloads live under.

        ``explicit`` (``--home``) first, then ``OMNIA_INFER_HOME`` (or 0.3's ``OMNIA_LLM_HOME``).
        Otherwise the checkout this package runs from, as a hand-run checkout always did; an
        installed package, whose own folder is inside site-packages, falls back to
        ``~/.omnia-infer`` instead of writing there, or to 0.3's ``~/.omnia-llm`` while only that
        one exists.
        """
        chosen = explicit or os.environ.get(HOME_ENV) or os.environ.get(LEGACY_HOME_ENV)
        if chosen:
            return Path(chosen).expanduser().resolve()
        if (self.checkout / "pyproject.toml").is_file():
            return self.checkout
        home, legacy = self.installed.expanduser(), self.legacy_installed.expanduser()
        if not home.exists() and legacy.is_dir():
            print(f"omnia-infer: using the 0.3 home {legacy}; rename it to {home} to drop this "
                  "notice", file=sys.stderr)
            return legacy
        return home


def resolve_home(explicit: str | Path | None = None) -> Path:
    """The home for ``explicit`` on this machine (see :meth:`HomeResolver.resolve`)."""
    return HomeResolver().resolve(explicit)
