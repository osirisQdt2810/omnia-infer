"""``EngineRegistry``: name -> :class:`~omnia_infer.engines.engine.Engine` subclass.

Adding an engine is one ``Engine`` subclass with ``@register_engine("name")``, imported by its
kind package's ``__init__`` (``text/__init__.py`` etc.), plus a lock file and catalog entries. No
switch statement anywhere knows engine names (§2.3).
"""

from __future__ import annotations

from typing import Callable, TypeVar

from omnia_infer.core.registry import Registry

T = TypeVar("T", bound=type)

#: One registry for every kind of engine — text, stt, tts, embeddings, image alike.
ENGINES: Registry = Registry("engine")


def register_engine(name: str) -> Callable[[T], T]:
    return ENGINES.register(name)
