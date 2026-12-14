"""The op registry: every ``ops/<op>/op.toml``, read and validated strictly (§6.12, D41).

    KernelConfigError  an op or an implementation declared wrongly, or named but unknown
    ImplDecl           one implementation of an op: backend, architectures, dtypes, constraints,
                       priority, and where its class is (``entry``)
    OpDecl             one op: its shape dims, its parameters, its dtypes and implementations
    OpRegistry         ``load(ops_root)``; ``op(name)``, ``impls(op)``, ``names()``

The registry is data, not a list in code: an op is a folder with an ``op.toml``. An unknown key,
backend, dtype or constraint, a duplicate implementation, or an op whose folder and name differ
is an error when the registry loads, before any engine serves.
"""

from __future__ import annotations

import dataclasses
import importlib
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Mapping

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - 3.10 only
    import tomli as tomllib


class KernelConfigError(ValueError):
    """An ``op.toml`` that breaks the schema, or an op or implementation name nobody declares;
    the message names the file or the name."""


#: The backends an implementation may target (``impls/<backend>/``).
BACKENDS = ("metal", "cuda", "hip", "cpu")
#: The dtypes an op or an implementation may declare.
DTYPES = ("bfloat16", "float16", "float32")


@dataclasses.dataclass(frozen=True)
class ImplDecl:
    op: str
    #: Unique within its op: ``"metal_v1"``.
    name: str
    #: One of :data:`BACKENDS`.
    backend: str
    #: ``("apple-m1+",)``: an exact architecture, ``<family><generation>+`` for that generation
    #: and later, or ``"any"``.
    archs: tuple[str, ...]
    dtypes: tuple[str, ...]
    #: Per dim or parameter: an int (equal), a list (one of), or ``{min, max, multiple_of}``.
    constraints: Mapping[str, Any]
    #: Higher wins among the implementations whose constraints hold.
    priority: int
    #: ``"impls.metal.impl:MetalQmv4"``: the class, relative to its op's package.
    entry: str
    experimental: bool = False

    def load(self) -> type:
        """The implementation's class (imported on first use; a Metal one imports MLX only
        when built).

        Raises:
            KernelConfigError: the entry names no :class:`~omnia_kernels.core.impl.KernelImpl`.
        """
        from omnia_kernels.core.impl import KernelImpl

        module, _, name = self.entry.partition(":")
        found = getattr(importlib.import_module(f"omnia_kernels.ops.{self.op}.{module}"), name,
                        None)
        if not (isinstance(found, type) and issubclass(found, KernelImpl)):
            raise KernelConfigError(f"{self.op}/{self.name}: {self.entry} is not a KernelImpl")
        return found


@dataclasses.dataclass(frozen=True)
class OpDecl:
    name: str
    summary: str
    #: The shape a call is selected on, in order (``("m", "n", "k")``).
    dims: tuple[str, ...]
    #: The call's other parameters a constraint may name (``("bits", "group_size")``).
    params: tuple[str, ...]
    dtypes: tuple[str, ...]
    impls: tuple[ImplDecl, ...]


class OpRegistry:
    """Every op under one ``ops/`` folder."""

    FILE: ClassVar[str] = "op.toml"
    _OP_KEYS: ClassVar[frozenset[str]] = frozenset({"name", "summary", "dims", "params",
                                                    "dtypes"})
    _IMPL_KEYS: ClassVar[frozenset[str]] = frozenset({"name", "backend", "archs", "dtypes",
                                                      "priority", "entry", "experimental",
                                                      "constraints"})
    _RANGE_KEYS: ClassVar[frozenset[str]] = frozenset({"min", "max", "multiple_of"})

    def __init__(self, ops: Mapping[str, OpDecl]) -> None:
        self._ops = MappingProxyType(dict(ops))

    @classmethod
    def default(cls) -> OpRegistry:
        """The ops shipped with this package."""
        from omnia_kernels import LIBRARY_ROOT

        return cls.load(LIBRARY_ROOT / "ops")

    @classmethod
    def load(cls, ops_root: Path) -> OpRegistry:
        """Raises:
        KernelConfigError: an ``op.toml`` does not parse or breaks the schema."""
        ops: dict[str, OpDecl] = {}
        for path in sorted(ops_root.glob(f"*/{cls.FILE}")):
            op = cls._read(path)
            if op.name != path.parent.name:
                raise KernelConfigError(f"{path}: the op is named {op.name!r}, its folder "
                                        f"{path.parent.name!r}")
            ops[op.name] = op
        return cls(ops)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._ops))

    def op(self, name: str) -> OpDecl:
        """Raises:
        KernelConfigError: no op is named ``name``."""
        try:
            return self._ops[name]
        except KeyError:
            raise KernelConfigError(f"unknown op {name!r} (known: "
                                    f"{', '.join(self.names()) or 'none'})") from None

    def impls(self, op: str) -> tuple[ImplDecl, ...]:
        return self.op(op).impls

    def impl(self, op: str, name: str) -> ImplDecl:
        """Raises:
        KernelConfigError: ``op`` has no implementation ``name``."""
        for impl in self.impls(op):
            if impl.name == name:
                return impl
        raise KernelConfigError(f"op {op!r} has no implementation {name!r} (it has "
                                f"{', '.join(i.name for i in self.impls(op))})")

    # -- reading ----------------------------------------------------------------------------

    @classmethod
    def _read(cls, path: Path) -> OpDecl:
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise KernelConfigError(f"{path}: {exc}") from None
        unknown = sorted(set(data) - {"op", "impl"})
        if unknown:
            raise KernelConfigError(f"{path}: unknown table(s) {', '.join(unknown)}")
        table = cls._table(data.get("op"), f"{path}: [op]", cls._OP_KEYS)
        name = cls._str(table, "name", f"{path}: [op]")
        where = f"{path}: op {name!r}"
        dims = cls._strs(table, "dims", where)
        params = cls._strs(table, "params", where, required=False)
        names = (*dims, *params)
        if len(set(names)) != len(names):
            raise KernelConfigError(f"{where}: dims and params name each thing once, not "
                                    f"{list(names)}")
        dtypes = cls._dtypes(table, where)
        rows = data.get("impl", [])
        if not isinstance(rows, list):
            raise KernelConfigError(f"{where}: impl is an array of tables ([[impl]])")
        impls = tuple(cls._impl(name, row, f"{where} [[impl]] #{index + 1}",
                                (*dims, *params))
                      for index, row in enumerate(rows))
        seen: set[str] = set()
        for impl in impls:
            if impl.name in seen:
                raise KernelConfigError(f"{where}: the implementation {impl.name!r} is "
                                        "declared twice")
            seen.add(impl.name)
            if not set(impl.dtypes) <= set(dtypes):
                raise KernelConfigError(f"{where}: {impl.name} declares a dtype the op does "
                                        "not")
        return OpDecl(name, str(table.get("summary", "")), dims, params, dtypes, impls)

    @classmethod
    def _impl(cls, op: str, row: object, where: str, names: tuple[str, ...]) -> ImplDecl:
        table = cls._table(row, where, cls._IMPL_KEYS)
        backend = cls._str(table, "backend", where)
        if backend not in BACKENDS:
            raise KernelConfigError(f"{where}: backend {backend!r} is not one of {BACKENDS}")
        priority = table.get("priority")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise KernelConfigError(f"{where}: priority is an integer")
        experimental = table.get("experimental", False)
        if not isinstance(experimental, bool):
            raise KernelConfigError(f"{where}: experimental is true or false")
        constraints = table.get("constraints", {})
        if not isinstance(constraints, dict):
            raise KernelConfigError(f"{where}: constraints is a table")
        for key, value in constraints.items():
            cls._constraint(key, value, names, where)
        entry = cls._str(table, "entry", where)
        if ":" not in entry:
            raise KernelConfigError(f"{where}: entry is <module>:<class>, not {entry!r}")
        return ImplDecl(op=op, name=cls._str(table, "name", where), backend=backend,
                        archs=cls._strs(table, "archs", where), dtypes=cls._dtypes(table, where),
                        constraints=MappingProxyType(dict(constraints)), priority=priority,
                        entry=entry, experimental=experimental)

    @classmethod
    def _constraint(cls, key: str, value: object, names: tuple[str, ...], where: str) -> None:
        if key not in names:
            raise KernelConfigError(f"{where}: constraint {key!r} names no dim or parameter "
                                    f"of the op ({', '.join(names)})")
        if isinstance(value, bool):
            raise KernelConfigError(f"{where}: constraint {key} is not true or false")
        if isinstance(value, int):
            return
        if isinstance(value, list) and value and all(
                isinstance(v, int) and not isinstance(v, bool) for v in value):
            return
        if isinstance(value, dict) and value and set(value) <= cls._RANGE_KEYS and all(
                isinstance(v, int) and not isinstance(v, bool) for v in value.values()):
            if value.get("multiple_of", 1) <= 0:
                raise KernelConfigError(f"{where}: constraint {key}: multiple_of is above 0")
            if value.get("min", 0) > value.get("max", value.get("min", 0)):
                raise KernelConfigError(f"{where}: constraint {key}: min is above max")
            return
        raise KernelConfigError(f"{where}: constraint {key} is an int, a list of ints, or a "
                                f"table of {sorted(cls._RANGE_KEYS)}, not {value!r}")

    @staticmethod
    def _table(value: object, where: str, keys: frozenset[str]) -> dict:
        if not isinstance(value, dict):
            raise KernelConfigError(f"{where}: a table is required")
        unknown = sorted(set(value) - keys)
        if unknown:
            raise KernelConfigError(f"{where}: unknown key(s) {', '.join(unknown)}")
        return value

    @staticmethod
    def _str(table: dict, key: str, where: str) -> str:
        value = table.get(key)
        if not isinstance(value, str) or not value:
            raise KernelConfigError(f"{where}: {key} is a non-empty string")
        return value

    @staticmethod
    def _strs(table: dict, key: str, where: str, *, required: bool = True) -> tuple[str, ...]:
        value = table.get(key, [] if not required else None)
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value) or (
                required and not value):
            raise KernelConfigError(f"{where}: {key} is a list of strings")
        return tuple(value)

    @classmethod
    def _dtypes(cls, table: dict, where: str) -> tuple[str, ...]:
        dtypes = cls._strs(table, "dtypes", where)
        unknown = sorted(set(dtypes) - set(DTYPES))
        if unknown:
            raise KernelConfigError(f"{where}: unknown dtype(s) {', '.join(unknown)} (known: "
                                    f"{', '.join(DTYPES)})")
        return dtypes
