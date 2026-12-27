"""What the gateway knows of sentence_onnx: where a model's weights are, and where it runs."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.embeddings.backends.sentence_onnx.engine import SentenceOnnxEngine

CPU = Device("cpu", 0, "CPU", 0)


def _launch(model_id="all-minilm-l6-v2", **options):
    env = EngineEnv(Path("/h/env"), Path("/h/models"))
    return SentenceOnnxEngine().launch(
        ServedModel(id=model_id, kind="embeddings", mode="cpu", options=options), CPU, env, 9000)


def _after(argv, flag):
    return argv[argv.index(flag) + 1]


@pytest.mark.parametrize("model_id", ["all-minilm-l6-v2", "another-model"])
def test_a_model_is_served_from_its_own_folder(model_id):
    argv = _launch(model_id).argv
    assert _after(argv, "--model-id") == model_id
    assert Path(_after(argv, "--model-dir")) == Path("/h/models/embeddings") / model_id
    assert (_after(argv, "--host"), _after(argv, "--port")) == ("127.0.0.1", "9000")


def test_it_has_nothing_to_set():
    with pytest.raises(ConfigError, match=r"unknown option\(s\) threads; known: none"):
        _launch(threads=2)


def test_it_runs_on_every_processor_and_on_no_card():
    engine = SentenceOnnxEngine()
    for system, arch, accelerator in (("macos", "arm64", "metal"), ("linux", "x86_64", "cuda"),
                                      ("windows", "x86_64", "cpu")):
        env = Environment(Platform(system, arch, accelerator), MemoryModel("discrete", 8192))
        assert engine.support(Mode.CPU, env).supported
        assert not engine.support(Mode.GPU, env).supported
