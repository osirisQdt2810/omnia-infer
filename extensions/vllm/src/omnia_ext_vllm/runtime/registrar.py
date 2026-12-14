"""``OotRegistrar``: what :func:`omnia_ext_vllm.register` does in each vLLM process (D41).
Outside a supported vLLM on Linux CUDA it does nothing; there, it applies every registered
optimisation (each a ``VllmCustomOp``, registered as an out-of-tree custom op when its ops have
a CUDA or HIP implementation). vLLM registers custom ops before any model is known, so each
replacement reads its model's options when vLLM builds it.

    OotRegistrar  ``register()`` -> the vLLM op names registered
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from omnia_kernels.core.dispatch import DeviceInfo
from omnia_kernels.core.extension import EngineContext
from omnia_kernels.core.extension_registry import ExtensionRegistry
from omnia_kernels.core.registry import OpRegistry

_LOG = logging.getLogger("omnia_ext_vllm")


class OotRegistrar:
    def __init__(self, registry: Optional[OpRegistry] = None, checks: Any = None,
                 extensions: Optional[ExtensionRegistry] = None) -> None:
        self._registry = registry
        self._checks = checks
        self._extensions = extensions

    def register(self) -> tuple[str, ...]:
        from omnia_ext_vllm.runtime.registry import discovered
        from omnia_ext_vllm.system.checks import SystemChecks

        why_not = (self._checks or SystemChecks()).run()
        if why_not:
            _LOG.info("omnia extension off: %s", why_not)
            return ()
        ctx = EngineContext("vllm", self._registry or OpRegistry.default(), DeviceInfo("cuda"))
        extensions = self._extensions or discovered()
        registered = []
        for id_ in extensions.ids():
            optimisation = extensions.get(id_)()
            if optimisation.apply(ctx, {}):
                registered.append(getattr(optimisation, "vllm_name", id_))
        _LOG.info("omnia extension: %s", ", ".join(registered) or "no op to register")
        return tuple(registered)
