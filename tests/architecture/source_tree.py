"""The source tree as the architecture checks read it: every module, every package, and every
import each module makes — with where it makes it (module level, under ``TYPE_CHECKING``, or
deferred inside a function).

The checks take a :class:`SourceTree` rather than the installed package, so each one can also be
run against a small synthetic tree with a planted violation: that is how every check proves it
actually fails (``synthetic_tree``).
"""

from __future__ import annotations

import ast
import dataclasses
import sys
import textwrap
from functools import cached_property
from pathlib import Path
from typing import Iterable, Mapping, Optional

import omnia_infer

#: ``src/omnia_infer``.
SOURCE = Path(omnia_infer.__file__).resolve().parent
#: Where an import statement sits.
MODULE, TYPE_CHECKING, DEFERRED = "module", "type_checking", "deferred"


@dataclasses.dataclass(frozen=True)
class Import:
    """One imported dotted name (``a.b`` for ``import a.b``; ``a.b`` and ``a.b.c`` for
    ``from a.b import c``, since ``c`` may be a submodule) and where the statement sits."""

    targets: tuple[str, ...]
    where: str
    line: int

    @property
    def top(self) -> str:
        return self.targets[0].split(".")[0]


class Module:
    """One ``.py`` file of the tree."""

    def __init__(self, root: Path, path: Path) -> None:
        self.path = path
        self.rel = path.relative_to(root)
        #: Parts below the package root, without ``.py``: ``("server", "api", "app")``.
        self.parts = tuple(self.rel.with_suffix("").parts)
        self.name = path.stem
        self.package_parts = self.parts[:-1]

    @property
    def is_init(self) -> bool:
        return self.name == "__init__"

    @property
    def is_main(self) -> bool:
        return self.name == "__main__"

    @property
    def on_the_worker_side(self) -> bool:
        """Whether it runs inside an engine's environment (``test_workers.py``)."""
        return self.parts[0] == "engines" and "worker" in self.package_parts

    @property
    def dotted(self) -> str:
        parts = self.package_parts if self.is_init else self.parts
        return ".".join((root_name(), *parts))

    @cached_property
    def text(self) -> str:
        return self.path.read_text(encoding="utf-8")

    @cached_property
    def lines(self) -> int:
        return len(self.text.splitlines())

    @cached_property
    def tree(self) -> ast.Module:
        return ast.parse(self.text)

    @cached_property
    def docstring(self) -> str:
        return ast.get_docstring(self.tree) or ""

    @cached_property
    def imports(self) -> list[Import]:
        found: list[Import] = []
        self._collect(self.tree.body, MODULE, found)
        return found

    def _collect(self, body: Iterable[ast.stmt], where: str, found: list[Import]) -> None:
        for node in body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.append(Import((alias.name,), where, node.lineno))
            elif isinstance(node, ast.ImportFrom):
                if node.level or not node.module:
                    found.append(Import((f"<relative>{node.module or ''}",), where, node.lineno))
                    continue
                targets = (node.module, *(f"{node.module}.{a.name}" for a in node.names))
                found.append(Import(targets, where, node.lineno))
            elif isinstance(node, ast.If) and _is_type_checking(node.test):
                self._collect(node.body, TYPE_CHECKING, found)
                self._collect(node.orelse, where, found)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self._collect(node.body, DEFERRED if where == MODULE else where, found)
            else:
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, ast.stmt):
                        self._collect([child], where, found)
                    elif isinstance(child, ast.ExceptHandler):
                        self._collect(child.body, where, found)

    @cached_property
    def classes(self) -> list[ast.ClassDef]:
        """The classes defined at the module's top level."""
        return [node for node in self.tree.body if isinstance(node, ast.ClassDef)]

    def omnia_imports(self, *wheres: str) -> list[str]:
        """Every ``omnia_infer`` dotted name this module imports, at the given places (all
        when none are given)."""
        prefix = root_name() + "."
        return [target for imp in self.imports if not wheres or imp.where in wheres
                for target in imp.targets if target.startswith(prefix)]

    def __repr__(self) -> str:
        return f"Module({self.rel.as_posix()})"


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")


def last_name(node: ast.expr) -> str:
    """The last name of a base or decorator expression (``abc.ABC`` → ``ABC``)."""
    if isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def is_abstract(node: ast.ClassDef) -> bool:
    """An ``ABC`` subclass, an ``ABCMeta`` class or one with an abstract method; never a
    ``Protocol`` (structural: nothing implements it by subclassing)."""
    bases = {last_name(base) for base in node.bases}
    if "Protocol" in bases:
        return False
    if "ABC" in bases or any(last_name(k.value) == "ABCMeta" for k in node.keywords):
        return True
    return any(last_name(decorator) == "abstractmethod"
               for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
               for decorator in item.decorator_list)


def root_name() -> str:
    return SOURCE.name


def unit_of(dotted: str) -> str:
    """The box a dotted ``omnia_infer`` name belongs to: its top-level package; a root module is
    its own."""
    parts = dotted.split(".")[1:]
    if not parts:
        return "__init__"
    return parts[0]


class SourceTree:
    """Every module and package under one package root."""

    def __init__(self, root: Path = SOURCE) -> None:
        self.root = root
        self.modules = [Module(root, p) for p in sorted(root.rglob("*.py"))
                       if "__pycache__" not in p.parts]
        self.packages = sorted(p.parent for p in root.rglob("__init__.py")
                              if "__pycache__" not in p.parts)
        self._by_dotted = {m.dotted: m for m in self.modules}

    def module(self, dotted: str) -> Optional[Module]:
        return self._by_dotted.get(dotted)

    def package_parts(self, package: Path) -> tuple[str, ...]:
        return package.relative_to(self.root).parts

    def children(self, package: Path) -> tuple[list[Module], list[Path]]:
        """``(modules, subpackages)`` directly in ``package``; ``__init__`` is not a module."""
        modules = [m for m in self.modules if m.path.parent == package and not m.is_init]
        subpackages = [p for p in self.packages if p.parent == package]
        return modules, subpackages

    def reached(self, module: Module, *wheres: str) -> list[str]:
        """The ``omnia_infer`` dotted names ``module`` imports (at the given places; all when none
        are given), statement by statement: ``from a import b, C`` reaches ``a.b`` when that is a
        module of this tree, and ``a`` for what is not."""
        prefix = root_name() + "."
        found = []
        for imp in module.imports:
            if wheres and imp.where not in wheres:
                continue
            package, names = imp.targets[0], imp.targets[1:]
            reached = [name for name in names if self.module(name)]
            if len(reached) < len(names) or not names:
                reached.append(package)
            found += [target for target in reached
                      if target.startswith(prefix) or target == root_name()]
        return found

    def contracts(self, package: Path) -> dict[str, Module]:
        """The abstract classes the modules directly in ``package`` define, by name, and the
        module defining each."""
        modules, _ = self.children(package)
        return {node.name: module for module in modules for node in module.classes
                if is_abstract(node)}

    def importers_of(self, target: Module) -> list[Module]:
        """Every module that imports ``target`` (by its dotted name, or a name from it)."""
        return [m for m in self.modules if m is not target
                and target.dotted in m.omnia_imports()]


def synthetic_tree(tmp_path: Path, files: Mapping[str, str]) -> SourceTree:
    """A throwaway ``omnia_infer`` tree holding ``files`` (relative path -> source), for a check
    to prove it fails on a planted violation."""
    root = tmp_path / root_name()
    for rel, source in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source), encoding="utf-8")
    return SourceTree(root)


def stdlib(name: str) -> bool:
    # tomllib: from Python 3.11, and every import of it falls back to tomli
    return name in sys.stdlib_module_names or name in ("__future__", "tomllib")
