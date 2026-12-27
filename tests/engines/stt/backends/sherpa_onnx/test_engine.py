"""``SherpaOnnxEngine``: int8 Parakeet and Moonshine on a Mac's CPU (1.2). Its one build, its
argv and its options."""

from __future__ import annotations

import types

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.stt.backends.sherpa_onnx.engine import SherpaOnnxEngine

MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
WINDOWS = Environment(Platform("windows", "x86_64", "cpu"), MemoryModel("discrete", 16384))
LINUX = Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("discrete", 16384))
CPU = Device(backend="cpu", index=0, name="CPU", memory_total_mib=0)


def test_the_argv_carries_its_family_threads_and_language(tmp_path):
    env = EngineEnv(tmp_path / "env", tmp_path / "models")
    model = ServedModel(id="moonshine-base", kind="stt", mode="cpu",
                        options={"model": "moonshine-base/onnx", "cpu_threads": 2,
                                 "language": "en"},
                        additional_config={"stt.sherpa_onnx": {"model_type": "moonshine"}})

    argv = SherpaOnnxEngine().launch(model, CPU, env, 9000).argv

    assert argv[:5] == (str(env.python), "-m", "omnia_infer.engines.stt.worker", "--engine",
                        "sherpa_onnx")
    assert argv[argv.index("--model-dir") + 1] == str(
        tmp_path / "models" / "stt" / "moonshine-base" / "onnx")
    assert argv[argv.index("--additional-config") + 1] == (
        '{"stt.sherpa_onnx":{"model_type":"moonshine"}}')
    assert argv[-4:] == ("--cpu-threads", "2", "--language", "en")


def test_cpu_on_a_mac_with_apple_silicon_is_its_only_build_in_1_2():
    engine = SherpaOnnxEngine()
    assert engine.support(Mode.CPU, MAC).supported
    for mode, env in ((Mode.GPU, MAC), (Mode.CPU, WINDOWS), (Mode.CPU, LINUX)):
        assert engine.support(mode, env).reason_code == "no_build"
    (_python, lock) = engine.requirements(Mode.CPU, MAC).steps
    assert (lock.engine, lock.accelerator) == ("sherpa_onnx", "cpu")


def test_the_weights_are_its_variant_s_folder(tmp_path):
    variant = types.SimpleNamespace(assets=(types.SimpleNamespace(path="onnx/tokens.txt"),))
    assert SherpaOnnxEngine().weights_options(tmp_path / "moonshine-tiny", variant) == {
        "model": "moonshine-tiny/onnx"}


def test_a_negative_thread_count_is_a_config_error(tmp_path):
    model = ServedModel(id="m", kind="stt", mode="cpu", options={"model": "m",
                                                                 "cpu_threads": -1})
    with pytest.raises(ConfigError, match="cpu_threads"):
        SherpaOnnxEngine().launch(model, CPU, EngineEnv(tmp_path / "e", tmp_path / "m"), 1)
