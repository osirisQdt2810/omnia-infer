"""The home's ``config.toml`` tables, each read and written whole.

    TomlTable       read/replace ONE top-level ``[name]`` table, every other section untouched —
                    the one hand-rolled TOML writer every store here shares
    SelectionStore  ``[selection]``: what is chosen, surviving a restart (§2.5, §2.9)
    DevicesStore    ``[devices]``: ``operator_binaries``, ``exclusive`` and the probe settings
                    (§2.4)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from omnia_infer.core.errors import ConfigError

try:  # stdlib from 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - depends on the interpreter
    import tomli as tomllib  # type: ignore[no-redef]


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

    def write(self, table: dict) -> None:
        """Replace ``[name]`` in ``config.toml``, keeping every other section untouched (a
        hand-written ``[server]``/``[[models]]`` is read, never rewritten)."""
        existing_text = ""
        if self.config_file.is_file():
            existing_text = self.config_file.read_text(encoding="utf-8")
        kept = self._without_section(existing_text)
        new_text = kept + ("\n" if kept and not kept.endswith("\n\n") else "") + \
            _dump_table(self.name, table)
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.config_file.with_suffix(".tmp")
        tmp.write_text(new_text, encoding="utf-8")
        os.replace(tmp, self.config_file)

    def _without_section(self, text: str) -> str:
        """``text`` with its ``[name]`` section (and only that one) removed, line by line:
        simple and exact, since this store is the only writer of that section."""
        kept: list[str] = []
        skipping = False
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                skipping = stripped == f"[{self.name}]"
                if skipping:
                    continue
            if not skipping:
                kept.append(line)
        return "\n".join(kept).rstrip("\n")


class SelectionStore:
    """``[selection]`` in ``config.toml`` — what is chosen, as the catalog and the gateway see
    it."""

    def __init__(self, config_file: Path) -> None:
        self._table = TomlTable(config_file, "selection")

    @property
    def config_file(self) -> Path:
        return self._table.config_file

    def read(self) -> dict:
        return self._table.read()

    def write(self, table: dict) -> None:
        """Replace ``[selection]`` in ``config.toml``, keeping every other section untouched (a
        hand-written ``[server]``/``[devices]``/``[[models]]`` is read, never rewritten)."""
        self._table.write(table)


class DevicesStore:
    """``[devices]`` in ``config.toml`` — ``operator_binaries`` and the probe settings a home's
    own ``init`` writes, read back into its ``Environment`` at every ``serve``."""

    def __init__(self, config_file: Path) -> None:
        self._table = TomlTable(config_file, "devices")

    def read(self) -> dict:
        return self._table.read()

    def operator_binaries(self) -> dict[str, str]:
        raw = self.read().get("operator_binaries", {})
        return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}

    def exclusive(self) -> bool:
        """``[devices] exclusive``: a model computes only on a GPU no other OS user runs a
        process on. True unless the operator wrote ``false``.

        Raises:
            ConfigError: it is not ``true`` or ``false``.
        """
        value = self.read().get("exclusive", True)
        if not isinstance(value, bool):
            raise ConfigError(f"[devices] exclusive must be true or false, not {value!r}")
        return value

    def set_operator_binary(self, engine: str, path: str) -> None:
        """Record ``path`` as the operator's own binary for ``engine`` (``init
        --llamacpp-binary``)."""
        table = self.read()
        binaries = dict(table.get("operator_binaries", {}))
        binaries[engine] = path
        table["operator_binaries"] = binaries
        self._table.write(table)
