"""The home's ``config.toml``, read and written one table at a time: :class:`TomlTable`, the
one hand-rolled TOML writer every store shares, the constants the stores read, and the check
of a whole number they share.

Holds: ``TomlTable``, ``MAX_GPUS_ENV``, ``MAX_OFFLOAD_ENV``, ``CTX_SIZE_ENV``,
``LOG_FORMAT_ENV``, ``KV_CACHE_TYPES``, ``LOG_FORMATS``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional

from omnia_infer.core.errors import ConfigError

try:  # stdlib from 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - depends on the interpreter
    import tomli as tomllib  # type: ignore[no-redef]

#: How many GPUs the server may hold at once, ahead of ``[devices] max_gpus``.
MAX_GPUS_ENV = "OMNIA_INFER_MAX_GPUS"
#: The largest share of a model's weights kept in system RAM, ahead of ``[devices]
#: max_offload``.
MAX_OFFLOAD_ENV = "OMNIA_INFER_MAX_OFFLOAD"
#: Every text model's ``ctx_size``, unless its own ``[context."<model id>"]`` names one.
CTX_SIZE_ENV = "OMNIA_INFER_CTX_SIZE"
#: The gateway's log format, ahead of ``[logging] format``.
LOG_FORMAT_ENV = "OMNIA_INFER_LOG_FORMAT"
#: The KV cache types a ``[context."<model id>"] kv_cache_type`` may name (llama.cpp's own).
KV_CACHE_TYPES = ("f16", "q8_0", "q4_0")
#: The formats ``[logging] format`` may name (``LogSetup``'s own; kept here so the config store
#: imports nothing of the telemetry package).
LOG_FORMATS = ("text", "json")
#: A section header line, ``[name]`` or ``[[name]]``, a trailing comment allowed: group 1 is the
#: bracketed header without its comment.
_HEADER = re.compile(r"\s*(\[\[?[^\]#]*\]\]?)\s*(?:#.*)?$")


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key} = {_toml_value(v)}" for key, v in value.items()) + "}"
    raise TypeError(f"cannot write {value!r} as TOML")


def _dump_table(name: str, table: dict) -> str:
    """One ``[name]`` section: scalars and inline tables/arrays only."""
    lines = [f"[{name}]"]
    for key, value in table.items():
        lines.append(f"{key} = {_toml_value(value)}")
    return "\n".join(lines) + "\n"


class TomlTable:
    """``[name]`` inside one ``config.toml`` — read as a dict, or replaced whole."""

    def __init__(self, config_file: Path, name: str) -> None:
        self.config_file = config_file
        self.name = name

    def read(self) -> dict:
        if not self.config_file.is_file():
            return {}
        data = tomllib.loads(self.config_file.read_text(encoding="utf-8"))
        return data.get(self.name, {})

    def present(self) -> bool:
        """Whether ``config.toml`` has a ``[name]`` table at all (an empty one included)."""
        if not self.config_file.is_file():
            return False
        return self.name in tomllib.loads(self.config_file.read_text(encoding="utf-8"))

    @staticmethod
    def words(config_file: Path) -> set[str]:
        """Every name in the whole file: its keys, and the words of its texts."""
        found: set[str] = set()
        left: list[Any] = [tomllib.loads(config_file.read_text(encoding="utf-8"))
                           if config_file.is_file() else {}]
        while left:
            value = left.pop()
            if isinstance(value, dict):
                left += [*value, *value.values()]
            elif isinstance(value, list):
                left += value
            elif isinstance(value, str):
                found.update(re.findall(r"[\w.-]+", value))
        return found

    def write(self, table: dict, *, subtables: Optional[Mapping[str, dict]] = None) -> None:
        """Replace ``[name]`` in ``config.toml``, keeping every other section untouched (a
        hand-written ``[server]``/``[[models]]`` is read, never rewritten). With ``subtables``
        the whole family is replaced: ``[name]``, then one ``[name."<key>"]`` section per
        entry, and any ``[name.<key>]`` or ``[name."<key>"]`` section there was is dropped."""
        existing_text = ""
        if self.config_file.is_file():
            existing_text = self.config_file.read_text(encoding="utf-8")
        kept = self._without_section(existing_text, family=subtables is not None)
        sections = [_dump_table(self.name, table)]
        sections += [_dump_table(f'{self.name}."{key}"', sub)
                     for key, sub in (subtables or {}).items()]
        new_text = kept + ("\n" if kept and not kept.endswith("\n\n") else "") + \
            "\n".join(sections)
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.config_file.with_suffix(".tmp")
        tmp.write_text(new_text, encoding="utf-8")
        os.replace(tmp, self.config_file)

    def _without_section(self, text: str, *, family: bool = False) -> str:
        """``text`` with its ``[name]`` section (and only that one; with ``family`` its
        ``[name.*]`` sections too) removed, line by line: simple and exact, since this store is
        the only writer of that section."""
        kept: list[str] = []
        skipping = False
        for line in text.splitlines():
            header = _HEADER.match(line)
            if header is not None:
                name = header.group(1)
                skipping = name == f"[{self.name}]" or (
                    family and name.startswith(f"[{self.name}."))
                if skipping:
                    continue
            if not skipping:
                kept.append(line)
        return "\n".join(kept).rstrip("\n")



def _whole(value: Any, where: str, raw: Any = None) -> int:
    """``value`` when it is a whole number of 1 or more (never a bool or a float).

    Raises:
        ConfigError: it is not; the message shows ``raw`` when given, else ``value``.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{where} must be a whole number of 1 or more, not "
                          f"{value if raw is None else raw!r}")
    return value
