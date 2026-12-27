"""``ImpactGraph``: what bumping a pin touches, followed through each entry's ``used_by`` (D39).

    Codebase     what the references resolve against: the repository, its engines and its
                 catalog's models (handed in: ``core`` imports neither)
    Impact       the closure of some entries: engines, models, modules, tests and CI jobs, and
                 whether a change reaches outside the manifest (then the full suite runs)
    ImpactGraph  ``of(name)`` and ``changed(before, after, changed_files)``

An engine implies its own module, that module's mirrored tests and every catalog model one of
whose variants names it; a model implies the catalog's tests; an entry implies the generated
module it is rendered into, so a ``used_by`` stays short to write. A module implies the mirrored
tests of every package module that imports it too (its real consumers, which a ``used_by`` may
not name).
"""

from __future__ import annotations

import dataclasses
import functools
import re
import sys
from pathlib import Path
from typing import ClassVar, Iterable, Mapping, Optional, Sequence

from omnia_infer.bootstrap.commands.tools.deps.manifest import Entry, LockRow, Manifest
from omnia_infer.bootstrap.commands.tools.deps.render import PinsRenderer

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - 3.10 only
    import tomli as tomllib  # type: ignore[no-redef]


@dataclasses.dataclass(frozen=True)
class Codebase:
    """The repository a manifest describes."""

    root: Path
    #: Engine registry name -> its module (dotted).
    engines: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: Catalog model id -> the engines its variants name.
    models: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    #: Where the catalog's models are tested (repository paths).
    model_tests: tuple[str, ...] = ()

    WORKFLOWS: ClassVar[str] = ".github/workflows"
    PACKAGE: ClassVar[str] = "src/omnia_infer"

    def module_file(self, dotted: str) -> Optional[Path]:
        """``dotted``'s file (``<module>.py`` or ``<package>/__init__.py``); None if neither."""
        base = self.root / "src" / Path(*dotted.split("."))
        for path in (base.with_suffix(".py"), base / "__init__.py"):
            if path.is_file():
                return path
        return None

    def tests_of(self, dotted: str) -> tuple[str, ...]:
        """The tests mirroring ``dotted`` (``tests/<path>/test_<module>[_<aspect>].py``)."""
        parts = dotted.split(".")[1:]
        if not parts:
            return ()
        folder = self.root / "tests" / Path(*parts[:-1])
        found = {path for pattern in (f"test_{parts[-1]}.py", f"test_{parts[-1]}_*.py")
                 for path in folder.glob(pattern)}
        return tuple(sorted(path.relative_to(self.root).as_posix() for path in found))

    def importers_of(self, dotted: str) -> tuple[str, ...]:
        """The package's modules (dotted) whose source imports ``dotted``: ``import dotted``,
        ``from dotted import ...`` or ``from <its package> import <it>``."""
        parent, _, leaf = dotted.rpartition(".")
        name, package, leaf = re.escape(dotted), re.escape(parent), re.escape(leaf)
        pattern = re.compile(rf"^\s*(?:import\s+{name}\b|from\s+{name}\s+import\b"
                             rf"|from\s+{package}\s+import\s+(?:\([^)]*|[^\n(]*)\b{leaf}\b)",
                             re.M)
        return tuple(module for module, text in self._sources.items()
                     if module != dotted and pattern.search(text))

    @functools.cached_property
    def _sources(self) -> Mapping[str, str]:
        """Every package module (dotted) -> its source, read once."""
        src = self.root / "src"
        sources = {}
        for path in sorted((self.root / self.PACKAGE).rglob("*.py")):
            parts = path.relative_to(src).with_suffix("").parts
            dotted = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            sources[dotted] = path.read_text(encoding="utf-8", errors="replace")
        return sources

    def ci_jobs(self) -> frozenset[str]:
        """The job ids of every workflow (two-space keys under ``jobs:``)."""
        found: set[str] = set()
        for workflow in sorted((self.root / self.WORKFLOWS).glob("*.yml")):
            text = workflow.read_text(encoding="utf-8")
            jobs = text.split("\njobs:\n", 1)[1] if "\njobs:\n" in text else ""
            found.update(re.findall(r"^  ([A-Za-z0-9_-]+):\s*$", jobs, flags=re.M))
        return frozenset(found)

    def extras(self) -> Mapping[str, tuple[str, ...]]:
        """``pyproject.toml``'s optional dependencies, extra -> its requirements (none without
        the file)."""
        try:
            data = tomllib.loads((self.root / "pyproject.toml").read_text(encoding="utf-8"))
        except OSError:
            return {}
        extras = data.get("project", {}).get("optional-dependencies", {})
        return {name: tuple(reqs) for name, reqs in extras.items()}

    def lock_file(self, row: LockRow) -> Path:
        return self.root / self.PACKAGE / row.lock_path


@dataclasses.dataclass(frozen=True)
class Impact:
    entries: tuple[str, ...] = ()
    engines: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    modules: tuple[str, ...] = ()
    tests: tuple[str, ...] = ()
    ci_jobs: tuple[str, ...] = ()
    #: A changed file outside the manifest and the files generated from it.
    full_suite: bool = False

    def pytest_paths(self, always: Sequence[str]) -> Optional[tuple[str, ...]]:
        """What a manifest-only change runs: its tests plus ``always``; None for the full
        suite."""
        if self.full_suite:
            return None
        return tuple(dict.fromkeys((*self.tests, *always)))


class ImpactGraph:
    """Entries to everything they touch, in one repository."""

    def __init__(self, manifest: Manifest, codebase: Codebase,
                 renderer: Optional[PinsRenderer] = None) -> None:
        self._manifest = manifest
        self._codebase = codebase
        self._renderer = renderer or PinsRenderer()

    def of(self, name: str) -> Impact:
        """What the entries ``name`` stands for touch (``Manifest.find``).

        Raises:
            KeyError: no entry matches ``name``.
        """
        entries = self._manifest.find(name)
        if not entries:
            raise KeyError(f"no manifest entry matches {name!r}")
        return self._closure(entries)

    def changed(self, before: Optional[Manifest], after: Manifest,
                changed_files: Sequence[str]) -> Impact:
        """What going from ``before`` to ``after`` touches. The full suite runs when a changed
        file is neither the manifest nor generated from it, or when there was no manifest."""
        if before is None:
            return dataclasses.replace(self._closure(after.entries()), full_suite=True)
        old = {entry.ref: entry for entry in before.entries()}
        new = {entry.ref: entry for entry in after.entries()}
        touched = [entry for ref, entry in new.items() if old.get(ref) != entry]
        touched += [entry for ref, entry in old.items() if ref not in new]
        generated = {Manifest.DEFAULT_PATH, *self._renderer.generated_paths(before),
                     *self._renderer.generated_paths(after)}
        generated.update(f"{Codebase.PACKAGE}/{row.lock_path}"
                         for row in (*before.locks(), *after.locks()))
        full = any(path not in generated for path in changed_files)
        return dataclasses.replace(self._closure(touched), full_suite=full)

    def _closure(self, entries: Iterable[Entry]) -> Impact:
        refs: dict[str, set[str]] = {kind: set() for kind in ("engine", "model", "module",
                                                               "test", "ci")}
        names = []
        for entry in entries:
            names.append(entry.ref)
            refs["module"].update(self._renderer.modules_of(entry))
            implied = (f"engine:{entry.engine}",) if isinstance(entry, LockRow) else ()
            for ref in (*entry.used_by, *implied):
                kind, _, target = ref.partition(":")
                refs[kind].add(target)
        codebase = self._codebase
        for engine in refs["engine"]:
            module = codebase.engines.get(engine)
            if module:
                refs["module"].add(module)
            refs["model"].update(model for model, engines in codebase.models.items()
                                 if engine in engines)
        for module in refs["module"]:
            refs["test"].update(codebase.tests_of(module))
            for importer in codebase.importers_of(module):
                refs["test"].update(codebase.tests_of(importer))
        if refs["model"]:
            refs["test"].update(codebase.model_tests)
        return Impact(entries=tuple(sorted(names)), engines=tuple(sorted(refs["engine"])),
                      models=tuple(sorted(refs["model"])),
                      modules=tuple(sorted(refs["module"])),
                      tests=tuple(sorted(refs["test"])), ci_jobs=tuple(sorted(refs["ci"])))
