"""llama.cpp's bounded offload: with the model's layer count known, the last share of its
layers stays in system RAM (``-ngl`` takes the rest)."""

from __future__ import annotations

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
