"""``MlxWhisperEngine``: Whisper on Apple silicon's GPU (0.20). Its one build, its install plan, and
its options."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.base import Batching
from omnia_infer.engines.builds.requirements import PipLockRequirement, PythonRequirement
from omnia_infer.engines.stt.backends.mlx_whisper.engine import MlxWhisperEngine
from omnia_infer.engines.stt.backends.mlx_whisper.options import MlxWhisperOptions
from tests.engines.launches import told

MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
LINUX_CUDA = Environment(Platform("linux", "x86_64", "cuda"),
                         MemoryModel("discrete", 65536, {"gpu0": 24564}), cuda_driver="12.4")
APPLE = Device(backend="apple", index=0, name="Apple M4", memory_total_mib=16384)


def _model(**options) -> ServedModel:
    return ServedModel(id="whisper-medium", kind="stt", mode="gpu",
                       options={"model": "whisper-medium/mlx", **options})



def test_its_worker_is_told_the_cache_s_limit_and_downloads_nothing(tmp_path):
    env = EngineEnv(tmp_path / "env", tmp_path / "models")
    launch = MlxWhisperEngine().launch(_model(cache_limit_mib=0), APPLE, env, 8123)
    assert told(launch)[1]["cache_limit_mib"] == 0
    assert dict(launch.env) == {"HF_HUB_OFFLINE": "1"}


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
