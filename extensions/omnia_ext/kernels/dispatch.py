"""Choosing an op's implementation per call shape, and saying why (§6.12, D41).

    DeviceInfo  the device a process runs on: its backend and architecture
    Selection   the chosen implementation (None: the reference, the engine's stock path) and
                every other one with why it was rejected
    Dispatcher  ``select(op, dtype, shape, params)``, cached per key and logged once;
                ``kernel(...)``: the chosen implementation built and warmed up, or None

Authority, highest first: the model's own choice (``override``, from its catalog variant's
``additional_config``: never a global switch, D41), then the declarations (the highest priority
whose backend, architecture, dtype and constraints hold). A choice of an implementation nobody
declares is warned about, and the reference runs; so does an implementation that fails to build
or warm up (a Metal compile error on another chip): neither stops the engine.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from typing import Any, Callable, ClassVar, Mapping, Optional

from omnia_ext.kernels.registry import ImplDecl, KernelConfigError, OpRegistry

_LOG = logging.getLogger("omnia_ext.kernels.dispatch")


@dataclasses.dataclass(frozen=True)
class DeviceInfo:
    #: One of the registry's backends (``"metal"``, ``"cpu"``).
    backend: str
    #: ``"apple-m4"``; ``"any"`` when nothing more is known.
    arch: str = "any"

    _GENERATION: ClassVar[re.Pattern] = re.compile(r"^(.*?)(\d+)\+$")

    def matches(self, pattern: str) -> bool:
        """Whether an implementation's ``archs`` entry admits this device: ``"any"``, the exact
        architecture, or ``<family><generation>+`` (``apple-m1+`` admits ``apple-m4``)."""
        if pattern in ("any", self.arch):
            return True
        later = self._GENERATION.match(pattern)
        if later is None:
            return False
        own = re.match(rf"^{re.escape(later.group(1))}(\d+)", self.arch)
        return own is not None and int(own.group(1)) >= int(later.group(2))


@dataclasses.dataclass(frozen=True)
class Selection:
    #: None: the reference (the engine's own stock path).
    impl: Optional[ImplDecl]
    #: ``(implementation name, why)`` for every implementation not chosen.
    rejected: tuple[tuple[str, str], ...] = ()

    def describe(self) -> str:
        chosen = self.impl.name if self.impl else "reference"
        why = "; ".join(f"{name}: {reason}" for name, reason in self.rejected)
        return f"{chosen}" + (f" (rejected {why})" if why else "")


class Dispatcher:
    """One process's choices for every op it runs."""

    #: What an override names to force the reference.
    REFERENCE: ClassVar[str] = "reference"

    def __init__(self, registry: OpRegistry, device: DeviceInfo,
                 override: Optional[Mapping[str, str]] = None) -> None:
        """``override``: op -> the implementation the model chose (or ``"reference"``).

        Raises:
            KernelConfigError: ``override`` names an op nobody declares (an error at start-up,
                §6.12).
        """
        self._registry = registry
        self._device = device
        forced: dict[str, str] = {}
        for op, impl in (override or {}).items():
            names = {decl.name for decl in registry.impls(op)}
            if impl != self.REFERENCE and impl not in names:
                _LOG.warning("op %s has no implementation %r (it has %s): the reference runs",
                             op, impl, ", ".join(sorted(names)) or "none")
                impl = self.REFERENCE
            forced[op] = impl
        self._forced = forced
        self._selections: dict[tuple, Selection] = {}
        self._kernels: dict[tuple, Optional[Callable[..., Any]]] = {}
        self._built: dict[tuple[str, str], Any] = {}

    def select(self, op: str, dtype: str, shape: tuple[int, ...],
               params: Optional[Mapping[str, int]] = None) -> Selection:
        """The implementation for one call shape; cached, and logged the first time.

        Raises:
            KernelConfigError: ``op`` is unknown, or ``shape`` does not have its dims.
        """
        key = (op, dtype, tuple(shape), tuple(sorted((params or {}).items())))
        if key not in self._selections:
            self._selections[key] = self._choose(op, dtype, tuple(shape), dict(params or {}))
            _LOG.info("%s %s %s %s: %s", op, dtype, tuple(shape), dict(params or {}),
                      self._selections[key].describe())
        return self._selections[key]

    def kernel(self, op: str, dtype: str, shape: tuple[int, ...],
               params: Optional[Mapping[str, int]] = None) -> Optional[Callable[..., Any]]:
        """The chosen implementation, built once per implementation and warmed up once per
        shape; None for the reference, or when building or warming it failed (then it is
        rejected for that shape, with the error, and the selection says so)."""
        key = (op, dtype, tuple(shape), tuple(sorted((params or {}).items())))
        if key in self._kernels:
            return self._kernels[key]
        selection = self.select(op, dtype, shape, params)
        kernel = None
        if selection.impl is not None:
            try:
                kernel = self._build(selection.impl)
                kernel.warmup(dtype, tuple(shape), dict(params or {}))
            except Exception as exc:  # a compile error must never stop the engine
                kernel = None
                reason = f"failed to build: {type(exc).__name__}: {exc}"
                self._selections[key] = Selection(
                    None, ((selection.impl.name, reason), *selection.rejected))
                _LOG.warning("%s %s %s: %s", op, dtype, tuple(shape),
                             self._selections[key].describe())
        self._kernels[key] = kernel
        return kernel

    def _build(self, impl: ImplDecl) -> Any:
        built = self._built.get((impl.op, impl.name))
        if built is None:
            built = impl.load()()
            self._built[(impl.op, impl.name)] = built
        return built

    def _choose(self, op: str, dtype: str, shape: tuple[int, ...],
                params: dict[str, int]) -> Selection:
        decl = self._registry.op(op)
        if len(shape) != len(decl.dims):
            raise KernelConfigError(f"op {op!r} is selected on {decl.dims}, not the shape "
                                    f"{shape}")
        facts = {**dict(zip(decl.dims, shape, strict=True)), **params}
        forced = self._forced.get(op)
        rejected: list[tuple[str, str]] = []
        candidates = []
        for impl in sorted(decl.impls, key=lambda i: (-i.priority, i.name)):
            if forced is not None and impl.name != forced:
                rejected.append((impl.name, f"the model chose {forced}"))
                continue
            why = self._mismatch(impl, dtype, facts)
            if why:
                rejected.append((impl.name, why))
            else:
                candidates.append(impl)
        if not candidates:
            return Selection(None, tuple(rejected))
        chosen, *others = candidates
        rejected.extend((impl.name, f"lower priority than {chosen.name}") for impl in others)
        return Selection(chosen, tuple(rejected))

    def _mismatch(self, impl: ImplDecl, dtype: str, facts: Mapping[str, int]) -> str:
        """Why ``impl`` cannot run this call here; "" when it can."""
        if impl.backend != self._device.backend:
            return f"backend {impl.backend}, the device is {self._device.backend}"
        if not any(self._device.matches(arch) for arch in impl.archs):
            return f"architecture {self._device.arch} is not in {', '.join(impl.archs)}"
        if dtype not in impl.dtypes:
            return f"dtype {dtype} is not in {', '.join(impl.dtypes)}"
        for name, rule in impl.constraints.items():
            value = facts.get(name)
            if value is None:
                return f"{name} is not given"
            if not self._holds(rule, value):
                return f"{name}={value} breaks {rule!r}"
        return ""

    @staticmethod
    def _holds(rule: Any, value: int) -> bool:
        if isinstance(rule, int):
            return value == rule
        if isinstance(rule, (list, tuple)):
            return value in rule
        return (value >= rule.get("min", value) and value <= rule.get("max", value)
                and value % rule.get("multiple_of", 1) == 0)
