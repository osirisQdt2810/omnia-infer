"""``ModuleCatalog``: the native modules of a checkout, found by their ``ci.toml``.

A new native module needs no workflow edit: a ``ci.toml`` in a folder one of :attr:`GLOBS`
matches is all the ``Native (<os>)`` job needs to run it.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Collection, Iterable, Optional, Sequence

from scripts.ci.native.descriptor import Descriptor, DescriptorError


class ModuleCatalog:
    #: Where descriptors live, relative to the repository.
    GLOBS: ClassVar[tuple[str, ...]] = ("extensions/*/ci.toml", "native/*/*/ci.toml")
    #: A change to one of these affects every module: the driver, the workflow running it, and
    #: the package's own dependencies.
    EVERY_MODULE: ClassVar[tuple[str, ...]] = ("scripts/ci/**", ".github/workflows/pr-pipeline.yml",
                                               "pyproject.toml")

    def __init__(self, modules: Sequence[Descriptor]) -> None:
        names = [module.name for module in modules]
        if len(set(names)) != len(names):
            raise DescriptorError(f"two descriptors share a folder: {sorted(names)}")
        self._modules = tuple(sorted(modules, key=lambda module: module.name))

    @classmethod
    def discover(cls, root: Path) -> ModuleCatalog:
        """Every descriptor under ``root``.

        Raises:
            DescriptorError: one breaks the schema (the job fails: a broken descriptor must not
                silently drop its module).
        """
        paths = sorted({path for pattern in cls.GLOBS for path in root.glob(pattern)})
        return cls([Descriptor.read(path, root) for path in paths])

    def modules(self) -> tuple[Descriptor, ...]:
        return self._modules

    def names(self) -> tuple[str, ...]:
        return tuple(module.name for module in self._modules)

    def affected(self, changed: Optional[Iterable[str]]) -> tuple[str, ...]:
        """The modules a change to ``changed`` affects; every module when ``changed`` is None
        (the change is unknown) or touches :attr:`EVERY_MODULE`."""
        if changed is None:
            return self.names()
        changed = tuple(changed)
        everything = [Descriptor.glob(pattern) for pattern in self.EVERY_MODULE]
        if any(pattern.fullmatch(path) for path in changed for pattern in everything):
            return self.names()
        return tuple(module.name for module in self._modules if module.touched_by(changed))

    def select(self, os_name: str, wanted: Optional[Collection[str]]) -> list[Descriptor]:
        """The modules to run on ``os_name``: those that apply to it, among ``wanted`` (None:
        all). A wanted name no descriptor has (a module removed by the change) is ignored."""
        return [module for module in self._modules if module.applies_to(os_name)
                and (wanted is None or module.name in wanted)]

    def skipped(self, os_name: str, wanted: Optional[Collection[str]]) -> dict[str, str]:
        """Each module :meth:`select` leaves out on ``os_name``, with why."""
        reasons = {}
        for module in self._modules:
            if not module.applies_to(os_name):
                reasons[module.name] = f"not on {os_name}"
            elif wanted is not None and module.name not in wanted:
                reasons[module.name] = "not affected"
        return reasons

    @staticmethod
    def toolchains(modules: Iterable[Descriptor]) -> frozenset[str]:
        return frozenset(module.toolchain for module in modules)
