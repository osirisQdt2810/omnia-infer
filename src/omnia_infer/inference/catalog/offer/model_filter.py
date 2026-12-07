"""``ModelFilter``: what a server offers (D8), from ``OMNIA_INFER_MODELS`` or ``[catalog]
models``.

Syntax: patterns separated by commas or whitespace. Each pattern is
``[+|-]<kind>:<id-glob>[@cpu|@gpu]``, or ``[+|-]<id-glob>[@mode]`` for any kind. Empty offers
everything the availability rule allows here; with at least one include, only matches are
offered, then excludes are removed.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import os
import re
from typing import TYPE_CHECKING, Optional

from omnia_infer_client.schemas.common import Kind, Mode

from omnia_infer.core.errors import ConfigError

if TYPE_CHECKING:
    from omnia_infer.inference.catalog.models import ModelSpec

_KINDS = {k.value for k in Kind}
_MODES = {m.value for m in Mode}
_ENV_VAR = "OMNIA_INFER_MODELS"


@dataclasses.dataclass(frozen=True)
class _Pattern:
    include: bool
    kind: Optional[str]
    glob: str
    mode: Optional[str]
    raw: str


class ModelFilter:
    def __init__(self, raw: str = "") -> None:
        self.raw = (raw or "").strip()
        self._patterns = self._parse(self.raw)
        self._matched: set[str] = set()

    @classmethod
    def from_env_or_config(cls, config_value: str = "") -> "ModelFilter":
        return cls(os.environ.get(_ENV_VAR) or config_value or "")

    def offered(self, model: "ModelSpec", mode: Mode) -> bool:
        if not self._patterns:
            return True
        names = (model.id, *model.aliases)
        includes = [p for p in self._patterns if p.include]
        excludes = [p for p in self._patterns if not p.include]
        matched = [p for p in includes if self._matches(p, model, mode, names)]
        if includes and not matched:
            return False
        if any(self._matches(p, model, mode, names) for p in excludes):
            return False
        self._matched.update(p.raw for p in matched)
        return True

    def unmatched_patterns(self) -> list[str]:
        """Patterns that never matched anything (logged once as a warning, not an error)."""
        return [p.raw for p in self._patterns if p.include and p.raw not in self._matched]

    @staticmethod
    def _matches(pattern: _Pattern, model: "ModelSpec", mode: Mode, names: tuple) -> bool:
        if pattern.kind and pattern.kind != model.kind.value:
            return False
        if pattern.mode and pattern.mode != mode.value:
            return False
        return any(fnmatch.fnmatch(name, pattern.glob) for name in names)

    @classmethod
    def _parse(cls, raw: str) -> tuple[_Pattern, ...]:
        if not raw:
            return ()
        patterns = []
        for token in re.split(r"[,\s]+", raw):
            if not token:
                continue
            patterns.append(cls._parse_one(token))
        return tuple(patterns)

    @staticmethod
    def _parse_one(token: str) -> _Pattern:
        raw = token
        include = True
        if token[0] in "+-":
            include = token[0] == "+"
            token = token[1:]
        mode = None
        if "@" in token:
            token, mode = token.rsplit("@", 1)
            if mode not in _MODES:
                raise ConfigError(f"{_ENV_VAR}: unknown mode {mode!r} in {raw!r}")
        kind = None
        if ":" in token:
            kind, glob = token.split(":", 1)
            if kind not in _KINDS:
                raise ConfigError(f"{_ENV_VAR}: unknown kind {kind!r} in {raw!r}")
        else:
            glob = token
        if not glob:
            raise ConfigError(f"{_ENV_VAR}: empty pattern in {raw!r}")
        return _Pattern(include, kind, glob, mode, raw)
