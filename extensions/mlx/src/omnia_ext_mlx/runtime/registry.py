"""``REGISTRY``: the mlx extension's optimisations by id (D41). Every op binding
(``ops/<op>/``) and every model family's wiring (``models/<family>/``) registers itself here;
:func:`discovered` imports them all.

    REGISTRY    the ExtensionRegistry of engine ``mlx``
    discovered  REGISTRY, with every subpackage of ``ops`` and ``models`` imported
"""

from __future__ import annotations

from omnia_kernels.core.extension_registry import ExtensionRegistry

REGISTRY = ExtensionRegistry("mlx")


def discovered() -> ExtensionRegistry:
    REGISTRY.discover("omnia_ext_mlx.ops", "omnia_ext_mlx.models")
    return REGISTRY
