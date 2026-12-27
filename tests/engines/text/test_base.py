"""``TextEngine``: an operator's context settings laid over the catalog's, by each engine."""

from __future__ import annotations

import pytest

from omnia_infer.core.contracts.engine.launch import ServedModel
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home import ContextSettings
from omnia_infer.engines.registry import ENGINES


def _model() -> ServedModel:
    return ServedModel(id="m", kind="text", mode="gpu", options={"model": "x"})


class TestContextKeysAnEngineDoesNotUse:
    """A ``[context]`` key the engine does not use is ignored, never refused: a stale or another
    engine's setting must not stop the gateway (the gateway warns about it at start)."""

    def test_an_engine_with_no_context_settings_ignores_them(self):
        settings = ContextSettings(ctx_size=8192, parallel=2, kv_cache_type="q8_0")
        engine = ENGINES.get("mlx")()
        assert engine.unused_context(settings) == ("ctx_size", "parallel", "kv_cache_type")
        assert engine.with_context(_model(), settings) == _model()

    def test_vllm_metal_ignores_a_kv_cache_type_it_has_no_equivalent_for(self):
        engine = ENGINES.get("vllm_metal")()
        assert engine.unused_context(ContextSettings(kv_cache_type="q8_0")) == ("kv_cache_type",)
        assert engine.unused_context(ContextSettings(kv_cache_type="f16")) == ()
        model = engine.with_context(_model(), ContextSettings(parallel=2, kv_cache_type="q4_0"))
        assert (model.parallel, model.kv_cache_type) == (2, "")

    @pytest.mark.parametrize("name", ["llamacpp", "vllm"])
    def test_an_engine_that_uses_every_key_ignores_none(self, name):
        settings = ContextSettings(ctx_size=8192, parallel=2, kv_cache_type="q8_0")
        assert ENGINES.get(name)().unused_context(settings) == ()

    def test_a_bad_value_for_an_engine_that_uses_it_is_still_an_error(self):
        with pytest.raises(ConfigError, match="has no vLLM equivalent"):
            ENGINES.get("vllm")().with_context(_model(), ContextSettings(kv_cache_type="q4_0"))
