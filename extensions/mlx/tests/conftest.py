"""``pytest extensions/mlx/tests`` from a checkout: ``omnia_ext_mlx`` and ``omnia_kernels``
import from their ``src`` folders, with nothing installed; ``mlx_fakes`` (beside this file)
holds the fakes. The tests need mlx itself (the mlx lock, on a Mac) but no Metal device: a test
that runs a kernel skips without one."""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
for folder in (_ROOT / "extensions" / "kernels" / "src", _ROOT / "extensions" / "mlx" / "src"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


@pytest.fixture(autouse=True)
def _our_loggers_reset():
    """The launcher gives our loggers a handler and stops their propagation: undone after each
    test, so the next one's output is captured afresh."""
    yield
    for name in ("omnia_ext_mlx", "omnia_kernels"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True
        logger.setLevel(logging.NOTSET)


@pytest.fixture
def fake_mlx_lm(monkeypatch):
    """``mlx_lm``, ``mlx_lm.utils`` and ``mlx_lm.server`` as fakes whose ``load`` returns a
    small model (``mlx_fakes.Model``) and a tokenizer."""
    from mlx_fakes import Model

    utils = types.ModuleType("mlx_lm.utils")
    server = types.ModuleType("mlx_lm.server")
    package = types.ModuleType("mlx_lm")
    package.utils, package.server = utils, server

    def load(path, **kwargs):
        return Model(), "tokenizer"

    utils.load = server.load = load
    for name, module in (("mlx_lm", package), ("mlx_lm.utils", utils),
                         ("mlx_lm.server", server)):
        monkeypatch.setitem(sys.modules, name, module)
    return package
