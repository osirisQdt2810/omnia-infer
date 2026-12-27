"""``MlxWhisperEngine``: Whisper on Apple silicon's GPU (0.20). Its argv, its one build, its
install plan, where its weights are found, and its options."""

from __future__ import annotations

import types

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.base import Batching
from omnia_infer.engines.builds.requirements import PipLockRequirement, PythonRequirement
from omnia_infer.engines.stt.backends.mlx_whisper.engine import MlxWhisperEngine, MlxWhisperOptions

MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
LINUX_CUDA = Environment(Platform("linux", "x86_64", "cuda"),
                         MemoryModel("discrete", 65536, {"gpu0": 24564}), cuda_driver="12.4")
APPLE = Device(backend="apple", index=0, name="Apple M4", memory_total_mib=16384)


def _model(**options) -> ServedModel:
    return ServedModel(id="whisper-medium", kind="stt", mode="gpu",
                       options={"model": "whisper-medium/mlx", **options})


def test_the_argv_is_the_speech_worker_on_mlx_whisper_offline(tmp_path):
    env = EngineEnv(tmp_path / "engines" / "mlx_whisper" / "env", tmp_path / "models")

    launch = MlxWhisperEngine().launch(_model(), APPLE, env, 8123)

    assert launch.argv == (
        str(env.python), "-m", "omnia_infer.engines.stt.worker", "--engine", "mlx_whisper",
        "--model-dir", str(tmp_path / "models" / "stt" / "whisper-medium" / "mlx"),
        "--model-id", "whisper-medium", "--host", "127.0.0.1", "--port", "8123",
        "--streaming", "auto",
        "--cache-limit-mib", "256")
    assert "--additional-config" not in launch.argv
    assert dict(launch.env) == {"HF_HUB_OFFLINE": "1"}


def test_an_absolute_model_dir_and_a_cache_limit_are_passed_on(tmp_path):
    env = EngineEnv(tmp_path / "env", tmp_path / "models")
    weights = tmp_path / "elsewhere"

    argv = MlxWhisperEngine().launch(_model(model=str(weights), cache_limit_mib=0), APPLE,
                                     env, 9000).argv

    assert argv[argv.index("--model-dir") + 1] == str(weights)
    assert argv[argv.index("--cache-limit-mib") + 1] == "0"


def test_gpu_mode_on_apple_silicon_is_its_only_build():
    engine = MlxWhisperEngine()
    assert engine.support(Mode.GPU, MAC).supported
    assert engine.support(Mode.CPU, MAC).reason_code == "no_build"
    assert engine.support(Mode.GPU, LINUX_CUDA).reason_code == "no_build"
    assert engine.support(Mode.CPU, LINUX_CUDA).reason_code == "no_build"


def test_its_plan_is_python_3_13_then_its_metal_lock():
    steps = MlxWhisperEngine().requirements(Mode.GPU, MAC).steps

    assert [type(step) for step in steps] == [PythonRequirement, PipLockRequirement]
    assert steps[0] == PythonRequirement((3, 13), (3, 14))
    assert (steps[1].engine, steps[1].os, steps[1].arch, steps[1].accelerator) == (
        "mlx_whisper", "macos", "arm64", "metal")


def test_the_weights_are_found_in_the_variant_s_own_folder(tmp_path):
    variant = types.SimpleNamespace(assets=(types.SimpleNamespace(path="mlx/config.json"),))
    engine = MlxWhisperEngine()

    assert engine.weights_options(tmp_path / "whisper-medium", variant) == {
        "model": "whisper-medium/mlx"}
    assert engine.weights_options(tmp_path / "whisper-medium",
                                  types.SimpleNamespace(assets=())) == {"model": "whisper-medium"}


def test_one_request_at_a_time_and_no_gauges():
    engine = MlxWhisperEngine()
    assert engine.batching is Batching.NONE
    assert engine.sequence_limit(_model()) == 1
    assert engine.gauges.path == ""


@pytest.mark.parametrize("options, message", [
    ({"model": ""}, "no model"),
    ({"model": "m", "cache_limit_mib": -1}, "cache_limit_mib"),
])
def test_bad_options_are_refused(options, message):
    with pytest.raises(ValueError, match=message):
        MlxWhisperOptions(**options)


def test_bad_options_reach_the_operator_as_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="cache_limit_mib"):
        MlxWhisperEngine().launch(_model(cache_limit_mib=-5), APPLE,
                                  EngineEnv(tmp_path / "env", tmp_path / "models"), 8000)


def test_a_forced_language_goes_to_the_worker(tmp_path):
    argv = MlxWhisperEngine().launch(_model(language="en"), APPLE,
                                     EngineEnv(tmp_path / "env", tmp_path / "models"), 1).argv
    assert argv[-2:] == ("--language", "en")
