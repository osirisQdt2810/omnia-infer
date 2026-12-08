"""llama.cpp's bounded offload: with the model's layer count known, the last share of its
layers stays in system RAM (``-ngl`` takes the rest). Its context: ``-c`` shared out over the
parallel slots, one request to a slot."""

from __future__ import annotations

import dataclasses

from omnia_infer.inference.engines.launch import EngineEnv, ServedModel
from omnia_infer.inference.engines.text.llamacpp import LlamaCppEngine
from tests.helpers import gpu


def _model(**options):
    return ServedModel(id="qwen3", kind="text", mode="gpu", required_mib=3900,
                       options={"model": "/weights/qwen3.gguf", "gpu_layers": 999, **options})


def test_a_model_with_no_layer_count_cannot_offload():
    assert not LlamaCppEngine().can_offload(_model())


def test_an_offloaded_model_keeps_the_rest_of_its_layers_on_the_gpu(tmp_path):
    engine = LlamaCppEngine()
    model = _model(layers=36)
    assert engine.can_offload(model)
    offloaded = engine.offloaded(model, 0.25)
    assert offloaded.options["gpu_layers"] == 27 and offloaded.required_mib == 2925
    argv = list(engine.launch(offloaded, gpu(0), EngineEnv(tmp_path / "env", tmp_path),
                              8800).argv)
    assert argv[argv.index("-ngl") + 1] == "27"


class TestTheContextOfOneRequest:
    def test_one_slot_holds_the_whole_context(self):
        model = dataclasses.replace(_model(), ctx_size=8192)
        assert LlamaCppEngine().context_tokens(model) == 8192

    def test_parallel_slots_share_it_out(self):
        model = dataclasses.replace(_model(), ctx_size=16384, server_args=("-np", "2", "--jinja"))
        assert LlamaCppEngine().context_tokens(model) == 8192

    def test_a_unified_kv_cache_lets_one_request_use_it_whole(self):
        model = dataclasses.replace(_model(), ctx_size=16384,
                                    server_args=("--parallel", "2", "-kvu"))
        assert LlamaCppEngine().context_tokens(model) == 16384

    def test_without_a_catalog_size_the_option_or_its_default_is_used(self):
        assert LlamaCppEngine().context_tokens(_model()) == 4096
        assert LlamaCppEngine().context_tokens(
            _model(ctx_size=12000, extra_args=["-np", "3"])) == 4000
