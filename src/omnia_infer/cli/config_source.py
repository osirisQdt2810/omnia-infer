"""Where a command's config comes from: ``-c``, the environment, or the home's own."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from omnia_infer.config import AppConfig, ConfigError


class ConfigSource:
    """Finds and loads the config for one home.

    ``-c`` first, then ``OMNIA_INFER_CONFIG`` (0.3's ``OMNIA_LLM_CONFIG`` is still read, so a
    deployed unit file's ``EnvironmentFile`` keeps working), then the home's own ``config.toml``
    (``omnia-infer init``). A relative path is the working directory's when it is a file there,
    else the home's.
    """

    def __init__(self, home: Path) -> None:
        self.home = home

    @staticmethod
    def from_environment() -> Optional[str]:
        """The config the environment names, if any."""
        return os.environ.get("OMNIA_INFER_CONFIG") or os.environ.get("OMNIA_LLM_CONFIG")

    def load(self, path: Optional[str]) -> AppConfig:
        """The config ``path`` names, or the one found as the class docstring says.

        Raises:
            ConfigError: none is named and the home has none, listing ``configs/*.toml``.
        """
        home = self.home
        chosen = path or self.from_environment()
        if not chosen and (home / "config.toml").is_file():
            chosen = str(home / "config.toml")  # a managed home's own (omnia-infer init)
        if not chosen:
            found = ", ".join(sorted(p.name for p in (home / "configs").glob("*.toml"))) or "none"
            raise ConfigError(f"no config given: pass -c configs/<name>.toml (available: {found})")
        candidate = Path(chosen)
        if not candidate.is_absolute() and not candidate.is_file():
            candidate = home / chosen
        return AppConfig.load(candidate, home=home)
