"""``ServedName``: requests for the gateway's id load the server's own model."""

from __future__ import annotations

import sys
import types

from omnia_ext.mlx.patches.served_name import ServedName


def _provider(monkeypatch):
    class ModelProvider:
        def load(self, model_path, adapter_path=None, draft_model_path=None):
            return (model_path, adapter_path, draft_model_path)

    server = types.ModuleType("mlx_lm.server")
    server.ModelProvider = ModelProvider
    package = types.ModuleType("mlx_lm")
    package.server = server
    monkeypatch.setitem(sys.modules, "mlx_lm", package)
    monkeypatch.setitem(sys.modules, "mlx_lm.server", server)
    return ModelProvider


def test_the_served_name_loads_the_server_s_own_model(monkeypatch):
    provider = _provider(monkeypatch)

    assert ServedName().apply("qwen3-4b") is True

    assert provider().load("qwen3-4b", None, "default_model") == (
        "default_model", None, "default_model")
    assert provider().load("org/other")[0] == "org/other"


def test_an_mlx_lm_without_a_model_provider_is_left_alone(monkeypatch, caplog):
    _provider(monkeypatch)
    del sys.modules["mlx_lm.server"].ModelProvider

    assert ServedName().apply("qwen3-4b") is False
    assert "no ModelProvider.load" in caplog.text
