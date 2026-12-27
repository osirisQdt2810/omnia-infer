"""``ENGINES``: every engine this package has, found by its folder.

An engine is the folder ``engines/<kind>/backends/<name>/`` with an ``engine.py`` in it, whose
``@register_engine("<name>")`` registers it as this module is imported.
"""

from __future__ import annotations

from omnia_infer.client.schemas.values import Kind
from omnia_infer.core.registry import Registry
from omnia_infer.engines import base


def _found() -> Registry[base.Engine]:
    for kind in Kind:
        base.ENGINES.fill(f"omnia_infer.engines.{kind.value}.backends", "engine")
    return base.ENGINES


#: Engine name -> its class.
ENGINES = _found()
