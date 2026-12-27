"""``NemoEngine``: NeMo on a CUDA GPU (1.5, D50). Its one build, its argv, its plan, where its
weights are found, and its options."""

from __future__ import annotations

import types

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.builds.requirements import PipLockRequirement, PythonRequirement
from omnia_infer.engines.stt.backends.nemo.engine import NemoEngine

LINUX = Environment(Platform("linux", "x86_64", "cuda"),
                    MemoryModel("discrete", 65536, {"gpu0": 24564}), cuda_driver="12.6")
WINDOWS = Environment(Platform("windows", "x86_64", "cuda"),
                      MemoryModel("discrete", 65536, {"gpu0": 24564}), cuda_driver="12.6")
MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
GPU = Device(backend="nvidia", index=0, name="RTX A5000", memory_total_mib=24564)


def _model(**options):
    return ServedModel(id="nemotron-speech-streaming-en-0.6b", kind="stt", mode="gpu",
                       options={"model": "nemotron-speech-streaming-en-0.6b/nemo", **options},
                       additional_config={"stt.nemo": {"stream_context": [70, 1]}})


def test_the_argv_names_its_recogniser_window_device_and_language_offline(tmp_path):
    env = EngineEnv(tmp_path / "env", tmp_path / "models")

    launch = NemoEngine().launch(_model(language="en"), GPU, env, 8123)

    assert launch.argv == (
        str(env.python), "-m", "omnia_infer.engines.stt.worker", "--engine", "nemo",
        "--model-dir",
        str(tmp_path / "models" / "stt" / "nemotron-speech-streaming-en-0.6b" / "nemo"),
        "--model-id", "nemotron-speech-streaming-en-0.6b", "--host", "127.0.0.1", "--port",
        "8123", "--streaming", "auto",
        "--additional-config", '{"stt.nemo":{"stream_context":[70,1]}}',
        "--device", "cuda", "--language", "en")
    assert dict(launch.env) == {"HF_HUB_OFFLINE": "1"}


def test_the_streaming_knob_reaches_the_worker(monkeypatch, tmp_path):
    monkeypatch.setenv("OMNIA_INFER_STT_STREAMING", "redecode")
    launch = NemoEngine().launch(_model(), GPU, EngineEnv(tmp_path / "e", tmp_path / "m"), 1)
    assert launch.argv[launch.argv.index("--streaming") + 1] == "redecode"


def test_gpu_on_linux_cuda_is_its_only_build():
    engine = NemoEngine()
    assert engine.support(Mode.GPU, LINUX).supported
    for mode, env in ((Mode.CPU, LINUX), (Mode.GPU, WINDOWS), (Mode.GPU, MAC)):
        assert engine.support(mode, env).reason_code == "no_build"


def test_its_plan_is_python_3_12_then_its_cuda_lock():
    steps = NemoEngine().requirements(Mode.GPU, LINUX).steps
    assert [type(s) for s in steps] == [PythonRequirement, PipLockRequirement]
    assert (steps[1].engine, steps[1].accelerator) == ("nemo", "cuda")


def test_the_weights_are_its_variant_s_folder(tmp_path):
    variant = types.SimpleNamespace(assets=(types.SimpleNamespace(path="nemo/m.nemo"),))
    assert NemoEngine().weights_options(tmp_path / "nemotron", variant) == {
        "model": "nemotron/nemo"}


def test_a_model_without_a_folder_is_refused():
    with pytest.raises(ConfigError):
        NemoEngine().check_options(ServedModel(id="x", kind="stt", mode="gpu", options={}))
