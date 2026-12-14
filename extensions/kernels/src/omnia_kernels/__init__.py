"""omnia-kernels: Omnia's op library (docs/architecture.md §6.12, D41).

    core/      the registry, the dispatcher, the abstract bases of implementations and of the
               optimisations an engine's extension applies
    include/   shared kernel sources (Metal headers)
    ops/<op>/  one op each: op.toml, spec, reference, implementations

    LIBRARY_ROOT   the folder holding ``core/``, ``include/`` and ``ops/``
"""

from __future__ import annotations

from pathlib import Path

__version__ = "1.2.0"

#: Where ``core/``, ``include/`` and ``ops/`` sit (this package's own folder).
LIBRARY_ROOT = Path(__file__).resolve().parent
