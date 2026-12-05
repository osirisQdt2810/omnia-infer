"""The managed home's ``config.toml``, written as TOML from plain values."""

from __future__ import annotations

import json
from typing import Any


class TomlWriter:
    """Writes tables of plain values, and ``[[models]]`` with an options table, as TOML."""

    @classmethod
    def render(cls, data: dict[str, Any], comment: str) -> str:
        """``data`` (tables of plain values, and ``[[models]]`` with an options table) as TOML."""
        lines = [f"# {comment}", ""]
        for section, table in data.items():
            if section != "models":
                lines += [f"[{section}]", *(f"{k} = {cls._value(v)}" for k, v in table.items()),
                          ""]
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
        raise TypeError(f"no TOML for {value!r}")
