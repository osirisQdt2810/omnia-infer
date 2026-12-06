"""The managed home's ``config.toml``, written as TOML from plain values."""

from __future__ import annotations

import json
from typing import Any


class TomlWriter:
    """Writes tables of plain values (a nested table as a subtable, ``[managed.selection]``),
    and ``[[models]]`` with an options table, as TOML."""

    @classmethod
    def render(cls, data: dict[str, Any], comment: str) -> str:
        """``data`` (tables of plain values, and ``[[models]]`` with an options table) as TOML."""
        lines = [f"# {comment}", ""]
        for section, table in data.items():
            if section != "models":
                lines += cls._table(section, table)
        for model in data.get("models", []):
            lines.append("[[models]]")
            lines += [f"{k} = {cls._value(v)}" for k, v in model.items()
                      if not isinstance(v, dict)]
            for key, table in model.items():
                if isinstance(table, dict):
                    lines += [f"[models.{key}]",
                              *(f"{k} = {cls._value(v)}" for k, v in table.items())]
            lines.append("")
        return "\n".join(lines)

    @classmethod
    def _table(cls, name: str, table: dict[str, Any]) -> list[str]:
        """``[name]`` and its values, then each table in it as ``[name.key]``, whose own tables
        are written inline (``text = {model = "...", mode = "gpu"}``)."""
        nested = "." not in name
        lines = [f"[{name}]", *(f"{k} = {cls._value(v)}" for k, v in table.items()
                                if not (nested and isinstance(v, dict))), ""]
        for key, value in table.items():
            if nested and isinstance(value, dict):
                lines += cls._table(f"{name}.{key}", value)
        return lines

    @classmethod
    def _value(cls, value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)):
            return repr(value)
        if isinstance(value, str):
            # A TOML basic string takes JSON's escapes, Windows' backslashes included.
            return json.dumps(value)
        if isinstance(value, (list, tuple)):
            return "[" + ", ".join(cls._value(item) for item in value) + "]"
        if isinstance(value, dict):  # inside a value: an inline table
            return "{" + ", ".join(f"{k} = {cls._value(v)}" for k, v in value.items()) + "}"
        raise TypeError(f"no TOML for {value!r}")
