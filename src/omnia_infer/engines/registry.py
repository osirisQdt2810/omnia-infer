"""``ENGINES``: every engine this package has, found by its folder.

An engine is the folder ``engines/<kind>/<name>/`` with an ``engine.py`` in it; importing this
module imports each one, whose ``@register_engine("<name>")`` registers it. There is no list to
edit: a new folder is a new engine.
"""

from __future__ import annotations

import importlib
from pathlib import Path

from omnia_infer.client.schemas.values import Kind
from omnia_infer.core.registry import Registry
from omnia_infer.engines import base


def _found() -> Registry[base.Engine]:
    """The registry the engines' decorators fill, once every engine's module is imported."""
    here = Path(__file__).parent
    for kind in Kind:
        for module in sorted((here / kind.value).glob("*/engine.py")):
            importlib.import_module(
                f"omnia_infer.engines.{kind.value}.{module.parent.name}.engine")
    return base.ENGINES


#: Engine name -> its class.
ENGINES = _found()
