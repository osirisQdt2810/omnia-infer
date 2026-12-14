"""omnia-ext-mlx: the mlx engine's extension (docs/architecture.md §6.12, D41), installed into
the mlx engine's own venv; the engine launches every model through it
(``python -m omnia_ext_mlx``).

    runtime/          the launcher, the loader patch, the registry, the engine-side base
    system/           whether it may run here (Metal, the tested mlx)
    patch/            version-guarded patches and their guard (the served name; tested.py)
    ops/<op>/         one kernels op bound to mlx (qmv4: the quantised linear's layer; the
                      fused decode ops qkv4, qkrope, qmvadd4, qmlp4)
    models/<family>/  a model family's wiring of ops (qwen3: the fused decode step; qmv4 on
                      its MLP only)

This module is the entry point only: :func:`main`.
"""

from __future__ import annotations

from typing import Optional, Sequence

__version__ = "1.2.0"


def main(argv: Optional[Sequence[str]] = None) -> None:
    """``python -m omnia_ext_mlx [--served-model-name ID] [--ops ...] [--additional-config
    JSON] -- <mlx_lm.server arguments>``."""
    import sys

    from omnia_ext_mlx.runtime.serve import ExtServer

    ExtServer(sys.argv[1:] if argv is None else argv).run()
