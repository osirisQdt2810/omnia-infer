"""What an engine's extension applies, and the per-model options that drive it (D41).

    EngineContext     what an optimisation is given about the engine process: the engine, the
                      op registry and the device
    Extension         the abstract base of one optimisation: an op bound to one engine
                      (``qmv4``), or a model family's wiring of ops (``qwen3.qmv4_mlp``);
                      ``apply(ctx, additional_config)``
    AdditionalConfig  a model's ``additional_config`` (its catalog variant's), checked against
                      the optimisations it can run

A kernel is an optimisation for particular models' ops, never a global switch: a catalog
variant lists the ops it may run (``extensions = ("qmv4",)``) and names the optimisations it
uses in ``additional_config``, each with its options (``{"qwen3.qmv4_mlp": {"impl":
"metal_v1"}}``, in the spirit of vLLM's ``--additional-config``); the engine's
:class:`~omnia_kernels.core.extension_registry.ExtensionRegistry` resolves the names. Each
optimisation reads only its own table; one serves every model that names it, each with its own
options, and a model may name several. An unknown key is warned about and ignored; an
implementation nobody declares is warned about, and the reference runs.
"""

from __future__ import annotations

import abc
import dataclasses
import logging
from typing import Any, ClassVar, Iterable, Mapping

from omnia_kernels.core.dispatch import DeviceInfo
from omnia_kernels.core.registry import OpRegistry

_LOG = logging.getLogger("omnia_kernels.extension")


@dataclasses.dataclass(frozen=True)
class EngineContext:
    #: The engine's registry name (``"mlx"``).
    engine: str
    registry: OpRegistry
    device: DeviceInfo


class AdditionalConfig:
    """A model's ``additional_config``: one table per optimisation it names."""

    @staticmethod
    def checked(config: Mapping[str, Any], ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        """``config`` kept to the tables of ``ids`` (the optimisations it may run), each a
        table; anything else is warned about and dropped."""
        known = set(ids)
        kept: dict[str, dict[str, Any]] = {}
        for key, table in (config or {}).items():
            if key not in known:
                _LOG.warning("additional_config: %r is no optimisation this model can run "
                             "(%s): ignored", key, ", ".join(sorted(known)) or "none")
            elif not isinstance(table, Mapping):
                _LOG.warning("additional_config: %r is %r, not a table: ignored", key, table)
            else:
                kept[key] = dict(table)
        return kept


class Extension(abc.ABC):
    """One optimisation of one engine, applied once at the engine's start."""

    #: Its id in its engine's registry and its table's key in ``additional_config``: an op's
    #: own binding is named as the op (``"qmv4"``), a model family's wiring
    #: ``<family>.<what>`` (``"qwen3.qmv4_mlp"``).
    id: ClassVar[str] = ""
    #: The ops of ``kernels/`` it runs: each must be among the model's ``extensions``.
    ops: ClassVar[tuple[str, ...]] = ()
    #: The keys it reads in its own table; ``impl`` picks one implementation of its ops
    #: (``"reference"``: the engine's stock path).
    option_keys: ClassVar[frozenset[str]] = frozenset({"impl"})

    def options(self, additional_config: Mapping[str, Any]) -> dict[str, Any]:
        """Its own table of ``additional_config``, without the keys it does not read (each
        warned about)."""
        raw = (additional_config or {}).get(self.id, {})
        if not isinstance(raw, Mapping):
            _LOG.warning("additional_config: %r is %r, not a table: ignored", self.id, raw)
            return {}
        table = dict(raw)
        for key in sorted(set(table) - self.option_keys):
            _LOG.warning("additional_config.%s: unknown key %r (it reads %s): ignored",
                         self.id, key, ", ".join(sorted(self.option_keys)))
            del table[key]
        return table

    def override(self, additional_config: Mapping[str, Any]) -> dict[str, str]:
        """The dispatcher's override for its ops: the table's ``impl``, if any."""
        impl = self.options(additional_config).get("impl")
        if impl is None:
            return {}
        if not isinstance(impl, str):
            _LOG.warning("additional_config.%s.impl is %r, not a name: ignored", self.id, impl)
            return {}
        return {op: impl for op in self.ops}

    @abc.abstractmethod
    def apply(self, ctx: EngineContext, additional_config: Mapping[str, Any]) -> bool:
        """Plug its ops in for this process, as the model's options say; False (logged) when
        it stays off and the engine's stock path runs."""
