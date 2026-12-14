"""``KvKeysSelector``: which ``KvKeys`` implementation a process runs (D43), from
``OMNIA_INFER_KV_KEYS`` (``envs``; the env wins over any config): ``auto`` (the default) runs
``RustKvKeys`` when the ``omnia-infer-kv`` wheel imports and ``PythonKvKeys`` otherwise;
``python`` forces the oracle; ``rust`` without a working wheel says so once in the log and runs
Python. The wheel is imported once a process, guarded: a missing one (an Intel Mac, Linux or
Windows on ARM, a free-threaded interpreter, a desktop without the ``[kv]`` extra) or a broken
one reads as absent. Which implementation runs is said once in the log.
"""

from __future__ import annotations

import importlib
import logging
from types import ModuleType
from typing import ClassVar, Optional

from omnia_infer import envs
from omnia_infer.core.kv_keys.contract import KvKeys
from omnia_infer.core.kv_keys.pure import PythonKvKeys
from omnia_infer.core.kv_keys.rust import RustKvKeys

_LOG = logging.getLogger(__name__)


class KvKeysSelector:
    """The implementation for the current ``OMNIA_INFER_KV_KEYS``, each built once."""

    MODULE: ClassVar[str] = "omnia_infer_kv"
    _module: ClassVar[Optional[ModuleType]] = None
    _imported: ClassVar[bool] = False
    _chosen: ClassVar[dict[str, KvKeys]] = {}

    @classmethod
    def selected(cls) -> KvKeys:
        """The implementation to run now (the env is read at every call)."""
        mode = envs.OMNIA_INFER_KV_KEYS
        chosen = cls._chosen.get(mode)
        if chosen is None:
            chosen = cls._chosen[mode] = cls._choose(mode)
            _LOG.info("KV keys and index: %s (OMNIA_INFER_KV_KEYS=%s)", chosen.name, mode)
        return chosen

    @classmethod
    def implementation(cls) -> str:
        """``rust`` or ``python``: what ``omnia_infer_kv_implementation_info`` says."""
        return cls.selected().name

    @classmethod
    def wheel(cls) -> Optional[ModuleType]:
        """The ``omnia_infer_kv`` module; None when it is missing or broken."""
        if not cls._imported:
            cls._imported = True
            cls._module = cls._import()
        return cls._module

    @classmethod
    def forget(cls) -> None:
        """Import and choose again at the next call (tests)."""
        cls._module, cls._imported, cls._chosen = None, False, {}

    @classmethod
    def _choose(cls, mode: str) -> KvKeys:
        if mode == "python":
            return PythonKvKeys()
        module = cls.wheel()
        if module is not None:
            return RustKvKeys(module)
        if mode == "rust":
            _LOG.warning("OMNIA_INFER_KV_KEYS=rust, but the omnia-infer-kv wheel does not "
                         "import here: the Python KV keys and index run")
        return PythonKvKeys()

    @classmethod
    def _import(cls) -> Optional[ModuleType]:
        try:
            return importlib.import_module(cls.MODULE)
        except ImportError:
            return None
        except Exception as exc:  # noqa: BLE001 - a broken wheel never stops the gateway
            _LOG.warning("omnia_infer_kv did not load (%s: %s)", type(exc).__name__, exc)
            return None
