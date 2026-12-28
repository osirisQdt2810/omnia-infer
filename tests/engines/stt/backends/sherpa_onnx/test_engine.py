"""``SherpaOnnxEngine``: int8 Parakeet and Moonshine on a Mac's CPU (1.2). Its one build, what its
worker is told, and its options."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.launch import EngineEnv, ServedModel
from omnia_infer.engines.stt.backends.sherpa_onnx.engine import SherpaOnnxEngine
from tests.engines.launches import told

MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
WINDOWS = Environment(Platform("windows", "x86_64", "cpu"), MemoryModel("discrete", 16384))
LINUX = Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("discrete", 16384))
CPU = Device(backend="cpu", index=0, name="CPU", memory_total_mib=0)


def test_its_worker_is_told_its_family_threads_and_language(tmp_path):
    env = EngineEnv(tmp_path / "env", tmp_path / "models")
    model = ServedModel(id="moonshine-base", kind="stt", mode="cpu",
                        options={"model": "moonshine-base/onnx", "cpu_threads": 2,
                                 "language": "en"},
                        additional_config={"stt.sherpa_onnx": {"model_type": "moonshine"}})

    folder, settings = told(SherpaOnnxEngine().launch(model, CPU, env, 9000))

    assert folder == tmp_path / "models" / "stt" / "moonshine-base" / "onnx"
    assert settings["model_type"] == "moonshine"
    assert (settings["cpu_threads"], settings["language"]) == (2, "en")


def test_cpu_on_a_mac_with_apple_silicon_is_its_only_build_in_1_2():
    engine = SherpaOnnxEngine()
    assert engine.support(Mode.CPU, MAC).supported
    for mode, env in ((Mode.GPU, MAC), (Mode.CPU, WINDOWS), (Mode.CPU, LINUX)):
        assert engine.support(mode, env).reason_code == "no_build"
    (_python, lock) = engine.requirements(Mode.CPU, MAC).steps
    assert (lock.engine, lock.accelerator) == ("sherpa_onnx", "cpu")



def test_a_negative_thread_count_is_a_config_error(tmp_path):
    model = ServedModel(id="m", kind="stt", mode="cpu", options={"model": "m",
                                                                 "cpu_threads": -1})
    with pytest.raises(ConfigError, match="cpu_threads"):
        SherpaOnnxEngine().launch(model, CPU, EngineEnv(tmp_path / "e", tmp_path / "m"), 1)
