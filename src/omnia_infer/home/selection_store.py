"""``SelectionStore``: ``[selection]`` in ``config.toml`` — what is chosen, as the catalog and
the gateway see it (§2.5, §2.9), surviving a restart."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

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
        return "[" + ", ".join(_inline(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key} = {_toml_value(v)}" for key, v in value.items()) + "}"
    raise TypeError(f"cannot write {value!r} as TOML")


def _inline(value: Any) -> str:
    return _toml_value(value)


def _dump_table(name: str, table: dict) -> str:
    """One ``[name]`` section: scalars and inline tables/arrays only — exactly what a
    ``[selection]`` table ever holds (§2.5)."""
    lines = [f"[{name}]"]
    for key, value in table.items():
        lines.append(f"{key} = {_toml_value(value)}")
    return "\n".join(lines) + "\n"


class SelectionStore:
    def __init__(self, config_file: Path) -> None:
        self.config_file = config_file

    def read(self) -> dict:
        if not self.config_file.is_file():
            return {}
        data = tomllib.loads(self.config_file.read_text(encoding="utf-8"))
        return data.get("selection", {})

    def write(self, table: dict) -> None:
        """Replace ``[selection]`` in ``config.toml``, keeping every other section untouched (a
        hand-written ``[server]``/``[devices]``/``[[models]]`` is read, never rewritten)."""
        existing_text = ""
        if self.config_file.is_file():
            existing_text = self.config_file.read_text(encoding="utf-8")
        kept = self._without_selection(existing_text)
        new_text = kept + ("\n" if kept and not kept.endswith("\n\n") else "") + \
            _dump_table("selection", table)
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.config_file.with_suffix(".tmp")
        tmp.write_text(new_text, encoding="utf-8")
        os.replace(tmp, self.config_file)

    @staticmethod
    def _without_selection(text: str) -> str:
        """``text`` with its ``[selection]`` section (and only that one) removed, line by line:
        simple and exact, since this store is the only writer of that section."""
        kept: list[str] = []
        skipping = False
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                skipping = stripped == "[selection]"
                if skipping:
                    continue
            if not skipping:
                kept.append(line)
        return "\n".join(kept).rstrip("\n")
