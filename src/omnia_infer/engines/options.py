"""Reading a model's ``[models.options]`` table into its engine's ``Options`` dataclass."""

from __future__ import annotations

import dataclasses
import typing
from typing import Any

from omnia_infer.config import ConfigError, ModelSpec

#: What an option of each type takes, in the words an error uses.
_WANTED = {bool: "true or false", int: "a whole number", float: "a number", str: "a string"}


@dataclasses.dataclass(frozen=True)
class NoOptions:
    """For an engine that takes none."""


class EngineOptions:
    """One engine's ``Options`` type, and the checks that fill it from a model's table."""

    def __init__(self, options_type: type) -> None:
        self.options_type = options_type

    def read(self, spec: ModelSpec, where: str) -> Any:
        """``spec``'s options as an ``Options`` instance.

        Raises:
            ConfigError: an unknown option, one of the wrong type, a required one missing, or a
                bad combination, named with ``where``.
        """
        hints = typing.get_type_hints(self.options_type)
        known = {f.name: hints[f.name] for f in dataclasses.fields(self.options_type)}
        unknown = set(spec.options) - set(known)
        if unknown:
            raise ConfigError(
                f"{where}: unknown option(s) {', '.join(sorted(unknown))}; "
                f"known: {', '.join(sorted(known)) or 'none'}"
            )
        values = {name: self._value(where, name, known[name], value)
                  for name, value in spec.options.items()}
        try:
            return self.options_type(**values)
        except (TypeError, ValueError) as exc:  # a required option missing; a bad combination
            raise ConfigError(f"{where}: {exc}") from None

    @classmethod
    def _value(cls, where: str, name: str, hint: Any, value: Any) -> Any:
        """``value`` as the option ``name``, of type ``hint``, takes it.

        A list becomes a tuple where the option is one, and a whole number a float. Nothing else
        is converted: a string where a list belongs is refused, not split into characters.

        Raises:
            ConfigError: naming the option and what it takes.
        """
        if typing.get_origin(hint) is tuple:
            item = typing.get_args(hint)[0]
            if isinstance(value, (list, tuple)) and all(cls._fits(item, v) for v in value):
                return tuple(value)
            wanted = f"a list, each item {_WANTED[item]}"
        elif hint in _WANTED:
            if cls._fits(hint, value):
                return float(value) if hint is float else value
            wanted = _WANTED[hint]
        else:
            return value  # a type with no rule here is the engine's own business
        raise ConfigError(f"{where}: option {name!r} must be {wanted}, not {value!r}")

    @staticmethod
    def _fits(hint: Any, value: Any) -> bool:
        """Whether a value, as TOML gives it, is a ``hint``: a bool is no number here, whatever
        Python's subclassing says, and a whole number is a fine float."""
        if isinstance(value, bool):
            return hint is bool
        return isinstance(value, (int, float) if hint is float else hint)
