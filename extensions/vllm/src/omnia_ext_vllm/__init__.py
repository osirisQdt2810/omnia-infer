"""omnia-ext-vllm: the vLLM extension's skeleton (docs/architecture.md §6.12, D41), Linux CUDA
only and not installed by default.

    runtime/          the registrar, the registry, the engine-side base (VllmCustomOp)
    system/           whether it may run here (Linux, CUDA, a tested vLLM)
    patch/            the version guard (tested.py)
    ops/<op>/         kernels ops bound to vLLM (none until an op has a CUDA implementation)
    models/<family>/  model families' wirings (none yet)

This module is the entry point only: :func:`register`, vLLM's ``vllm.general_plugins``.
"""

from __future__ import annotations

__version__ = "1.1.0"


def register() -> None:
    """The ``vllm.general_plugins`` entry point: a no-op outside a supported vLLM."""
    from omnia_ext_vllm.runtime.registrar import OotRegistrar

    OotRegistrar().register()
