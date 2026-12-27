"""``ParakeetMlxEngine``: Parakeet on Apple silicon's GPU (1.2). Its one build, its plan, and its
options."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.builds.requirements import PipLockRequirement, PythonRequirement
from omnia_infer.engines.stt.backends.parakeet_mlx.engine import ParakeetMlxEngine
from tests.engines.launches import told

MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
INTEL_MAC = Environment(Platform("macos", "x86_64", "cpu"), MemoryModel("unified", 16384))
LINUX = Environment(Platform("linux", "x86_64", "cuda"),
                    MemoryModel("discrete", 65536, {"gpu0": 24564}), cuda_driver="12.4")
APPLE = Device(backend="apple", index=0, name="Apple M4", memory_total_mib=16384)


def test_its_worker_is_told_the_cache_s_limit_and_downloads_nothing(tmp_path):
    model = ServedModel(id="p", kind="stt", mode="gpu", options={"model": "p/mlx",
                                                                 "cache_limit_mib": 64})
    launch = ParakeetMlxEngine().launch(model, APPLE, EngineEnv(tmp_path / "e", tmp_path / "m"), 1)
    assert told(launch)[1]["cache_limit_mib"] == 64
    assert dict(launch.env) == {"HF_HUB_OFFLINE": "1"}



def test_gpu_on_apple_silicon_is_its_only_build():
    engine = ParakeetMlxEngine()
    assert engine.support(Mode.GPU, MAC).supported
    for mode, env in ((Mode.CPU, MAC), (Mode.GPU, LINUX), (Mode.GPU, INTEL_MAC)):
        assert engine.support(mode, env).reason_code == "no_build"


def test_its_plan_is_python_3_13_then_its_metal_lock():
    steps = ParakeetMlxEngine().requirements(Mode.GPU, MAC).steps
    assert [type(s) for s in steps] == [PythonRequirement, PipLockRequirement]
    assert (steps[1].engine, steps[1].accelerator) == ("parakeet_mlx", "metal")



@pytest.mark.parametrize("options", [{"model": ""}, {"model": "m", "cache_limit_mib": -1}])
def test_bad_options_reach_the_operator_as_a_config_error(options, tmp_path):
    model = ServedModel(id="p", kind="stt", mode="gpu", options=options)
    with pytest.raises(ConfigError):
        ParakeetMlxEngine().launch(model, APPLE, EngineEnv(tmp_path / "e", tmp_path / "m"), 1)
