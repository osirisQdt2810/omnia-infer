"""``REGISTRY``: the vLLM extension's optimisations by id (D41). Every op binding
(``ops/<op>/``) and every model family's wiring (``models/<family>/``) registers itself here;
:func:`discovered` imports them all. None exists in 1.1.

    REGISTRY    the ExtensionRegistry of engine ``vllm``
    discovered  REGISTRY, with every subpackage of ``ops`` and ``models`` imported
"""

from __future__ import annotations

from omnia_kernels.core.extension_registry import ExtensionRegistry

REGISTRY = ExtensionRegistry("vllm")


def discovered() -> ExtensionRegistry:
    REGISTRY.discover("omnia_ext_vllm.ops", "omnia_ext_vllm.models")
    return REGISTRY
