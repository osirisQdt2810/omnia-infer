"""``OptimisationRegistry``: one engine's optimisations by id, each registered by itself (D41).

An engine's extension package keeps one registry; every op binding (``ops/<op>/``) and every
model family's wiring (``models/<family>/``) registers its class into it with
``@REGISTRY.register``, and :meth:`OptimisationRegistry.discover` imports those subpackages, so
adding one is a new subpackage and its tests, never an edit to a central list.
:meth:`OptimisationRegistry.resolve` turns a model's ``extensions`` and ``additional_config`` into
the optimisations it runs.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from typing import Any, Mapping, Sequence, TypeVar

from omnia_ext.base import AdditionalConfig, Optimisation
from omnia_ext.kernels.registry import KernelConfigError

_LOG = logging.getLogger("omnia_ext.options")
E = TypeVar("E", bound=type[Optimisation])


class OptimisationRegistry:
    def __init__(self, engine: str) -> None:
        self.engine = engine
        self._classes: dict[str, type[Optimisation]] = {}

    def register(self, cls: E) -> E:
        """A class decorator: ``cls`` under its ``id``.

        Raises:
            KernelConfigError: no id, no op, or an id already taken.
        """
        if not cls.id or not cls.ops:
            raise KernelConfigError(f"{cls.__name__}: an optimisation names its id and its ops")
        if cls.id in self._classes and self._classes[cls.id] is not cls:
            raise KernelConfigError(f"{self.engine}: the optimisation id {cls.id!r} is taken")
        self._classes[cls.id] = cls
        return cls

    def discover(self, *packages: str) -> None:
        """Import every subpackage of ``packages`` (each registering what it holds)."""
        for name in packages:
            package = importlib.import_module(name)
            for found in pkgutil.walk_packages(package.__path__, f"{name}."):
                importlib.import_module(found.name)

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._classes))

    def get(self, id_: str) -> type[Optimisation]:
        return self._classes[id_]

    def resolve(self, ops: Sequence[str],
                additional_config: Mapping[str, Any]) -> list[Optimisation]:
        """The optimisations a model runs, in a stable order: each id its
        ``additional_config`` names whose ops are all among ``ops``; and for an op no named id
        runs, that op's own binding (the id equal to the op).

        Raises:
            KernelConfigError: an op of ``ops`` nothing here runs (no plug point).
        """
        for op in ops:
            if not any(op in cls.ops for cls in self._classes.values()):
                raise KernelConfigError(f"the {self.engine} extension has no plug point for "
                                        f"{op} (it has {', '.join(self.ids()) or 'none'})")
        named = []
        for id_ in AdditionalConfig.checked(additional_config, self._classes):
            missing = sorted(set(self._classes[id_].ops) - set(ops))
            if missing:
                _LOG.warning("additional_config: %r runs %s, which the model's extensions do "
                             "not list: ignored", id_, ", ".join(missing))
            else:
                named.append(id_)
        covered = {op for id_ in named for op in self._classes[id_].ops}
        defaults = [op for op in ops if op not in covered and op in self._classes]
        return [self._classes[id_]() for id_ in dict.fromkeys((*named, *defaults))]
