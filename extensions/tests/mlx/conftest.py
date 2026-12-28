"""The tests need mlx itself (the mlx lock, on a Mac) but no Metal device: a test that runs a kernel
skips without one. ``fakes.py`` (beside this file) holds the fakes."""

from __future__ import annotations

import logging
import sys
import types

import pytest


@pytest.fixture(autouse=True)
def _our_loggers_reset():
    """The launcher gives our loggers a handler and stops their propagation: undone after each
    test, so the next one's output is captured afresh."""
    yield
    for name in ("omnia_ext",):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True
        logger.setLevel(logging.NOTSET)


@pytest.fixture
def fake_mlx_lm(monkeypatch):
    """``mlx_lm``, ``mlx_lm.utils`` and ``mlx_lm.server`` as fakes whose ``load`` returns a
    small model (``fakes.Model``) and a tokenizer."""
    from tests.mlx.fakes import Model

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
