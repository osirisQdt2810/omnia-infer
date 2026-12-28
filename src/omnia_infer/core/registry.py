"""One registration mechanism for every pluggable kind of thing — engines and device probes.

The same idea as Omnia's ``ProviderRegistry``: a class declares itself with a decorator, the
registry maps a NAME to the class, and configuration refers to it by that name. Adding an engine
or a device backend is therefore one folder with one subclass and one decorator
(:meth:`Registry.fill` finds it) — nothing else learns about it.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Name → class, for one kind of plug-in (``kind`` is only used in error messages)."""

    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._items: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        """Class decorator: make ``cls`` available as ``name``.

        Raises:
            ValueError: when ``name`` is already taken by a different class — two plug-ins
                silently answering to one name is how a config ends up running the wrong one.
        """

        def decorate(cls: type[T]) -> type[T]:
            existing = self._items.get(name)
            if existing is not None and existing is not cls:
                raise ValueError(f"{self._kind} {name!r} is already registered by {existing!r}")
            self._items[name] = cls
            cls.registry_name = name  # type: ignore[attr-defined]
            return cls

        return decorate

    def fill(self, package: str, module: str) -> "Registry[T]":
        """Every plug-in of this kind that has a folder: each ``<package>/<name>/<module>.py`` is
        imported, and its decorator registers it. A new folder is a new plug-in; there is no list
        to edit."""
        root = Path(importlib.import_module(package).__file__).parent
        for found in sorted(root.glob(f"*/{module}.py")):
            importlib.import_module(f"{package}.{found.parent.name}.{module}")
        return self

    def get(self, name: str) -> type[T]:
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(
                f"unknown {self._kind} {name!r}; known: {', '.join(self.names()) or 'none'}"
            ) from None

    def names(self) -> list[str]:
        return sorted(self._items)

    def items(self) -> list[tuple[str, type[T]]]:
        return sorted(self._items.items())
