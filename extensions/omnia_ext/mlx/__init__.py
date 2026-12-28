"""Inside mlx-lm's own server: some models' decode step on our kernels, and the model answering to
the name the gateway asks for. The gateway's half of this engine, how it installs and starts, is
``src/omnia_infer/engines/text/backends/mlx/``, whose ``extension`` names this folder.

    launcher.py  Launcher: ``python -m omnia_ext.mlx``: reads a model's options, applies them, then
                 runs mlx-lm's server
    base.py      MlxOptimisation: swaps layers of a model as mlx-lm loads it; REGISTRY
    checks.py    SystemChecks: a Metal device, and the versions tested (``extension.toml``)
    patches/     what is changed in mlx-lm's own code: its loader, the name it serves
    bindings/    one folder per op: our kernel put behind MLX's own layer
    models/      one folder per model family: which layers run which kernels
"""

from __future__ import annotations

from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> None:
    """``python -m omnia_ext.mlx [--served-model-name ID] [--ops ...] [--additional-config
    JSON] -- <mlx_lm.server arguments>``."""
    import sys

    from omnia_ext.mlx.launcher import Launcher

    Launcher(sys.argv[1:] if argv is None else argv).run()
