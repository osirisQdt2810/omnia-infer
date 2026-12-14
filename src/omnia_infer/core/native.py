"""``NativeKv``: the guarded import of ``omnia_infer_kv`` (D43), the KV block keys and prefix
index built in Rust and shipped as a per-platform wheel through the ``[kv]`` extra.

Where no wheel installs (an Intel Mac, Linux on ARM, Windows on ARM, a free-threaded
interpreter, or a desktop without the extra) or it fails to import, ``load()`` answers None and
the pure-Python implementations run, deciding exactly the same: they are the oracle the native
one is tested against. ``OMNIA_INFER_KV_NATIVE=0`` forces them (the test suite's switch). Which
one runs is said once in the log.
"""

from __future__ import annotations

import importlib
import logging
import os
from types import ModuleType
from typing import ClassVar, Optional

_LOG = logging.getLogger(__name__)


class NativeKv:
    """The native module, imported once per process."""

    #: ``0`` turns the native module off (any other value, or none, leaves it on).
    ENV: ClassVar[str] = "OMNIA_INFER_KV_NATIVE"
    MODULE: ClassVar[str] = "omnia_infer_kv"
    _loaded: ClassVar[Optional[ModuleType]] = None
    _tried: ClassVar[bool] = False

    @classmethod
    def load(cls) -> Optional[ModuleType]:
        """The ``omnia_infer_kv`` module; None when it is off, missing or broken."""
        if not cls._tried:
            cls._tried = True
            cls._loaded = cls._import()
            _LOG.info("KV keys and index: %s", cls.implementation())
        return cls._loaded

    @classmethod
    def implementation(cls) -> str:
        """``native`` or ``python``: what ``omnia_infer_kv_implementation_info`` says."""
        return "native" if cls.load() is not None else "python"

    @classmethod
    def forget(cls) -> None:
        """Import again at the next :meth:`load` (tests)."""
        cls._loaded, cls._tried = None, False

    @classmethod
    def _import(cls) -> Optional[ModuleType]:
        if os.environ.get(cls.ENV, "").strip() == "0":
            return None
        try:
            return importlib.import_module(cls.MODULE)
        except ImportError:
            return None
        except Exception as exc:  # noqa: BLE001 - a broken wheel never stops the gateway
            _LOG.warning("omnia_infer_kv did not load (%s: %s); the Python KV index runs",
                         type(exc).__name__, exc)
            return None
