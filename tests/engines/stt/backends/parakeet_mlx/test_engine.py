"""``ParakeetMlxEngine``: Parakeet on Apple silicon's GPU (1.2). Its one build, its argv, its
plan, where its weights are found, and its options."""

from __future__ import annotations

import types

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.builds.requirements import PipLockRequirement, PythonRequirement
from omnia_infer.engines.stt.backends.parakeet_mlx.engine import ParakeetMlxEngine

MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
INTEL_MAC = Environment(Platform("macos", "x86_64", "cpu"), MemoryModel("unified", 16384))
LINUX = Environment(Platform("linux", "x86_64", "cuda"),
                    MemoryModel("discrete", 65536, {"gpu0": 24564}), cuda_driver="12.4")
APPLE = Device(backend="apple", index=0, name="Apple M4", memory_total_mib=16384)


def _model(**options):
    return ServedModel(id="parakeet-tdt-0.6b-v2", kind="stt", mode="gpu",
                       options={"model": "parakeet-tdt-0.6b-v2/mlx", **options},
                       additional_config={"stt.parakeet_mlx": {"chunk_seconds": 20}})


def test_the_argv_names_its_recogniser_tables_and_language_offline(tmp_path):
    env = EngineEnv(tmp_path / "env", tmp_path / "models")

    launch = ParakeetMlxEngine().launch(_model(language="en"), APPLE, env, 8123)

    assert launch.argv == (
        str(env.python), "-m", "omnia_infer.engines.stt.worker", "--engine", "parakeet_mlx",
        "--model-dir", str(tmp_path / "models" / "stt" / "parakeet-tdt-0.6b-v2" / "mlx"),
        "--model-id", "parakeet-tdt-0.6b-v2", "--host", "127.0.0.1", "--port", "8123",
        "--streaming", "auto",
        "--additional-config", '{"stt.parakeet_mlx":{"chunk_seconds":20}}',
        "--cache-limit-mib", "256", "--language", "en")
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


def test_the_weights_are_its_variant_s_folder(tmp_path):
    variant = types.SimpleNamespace(assets=(types.SimpleNamespace(path="mlx/config.json"),))
    assert ParakeetMlxEngine().weights_options(tmp_path / "parakeet-tdt-0.6b-v2", variant) == {
        "model": "parakeet-tdt-0.6b-v2/mlx"}


@pytest.mark.parametrize("options", [{"model": ""}, {"model": "m", "cache_limit_mib": -1}])
def test_bad_options_reach_the_operator_as_a_config_error(options, tmp_path):
    model = ServedModel(id="p", kind="stt", mode="gpu", options=options)
    with pytest.raises(ConfigError):
        ParakeetMlxEngine().launch(model, APPLE, EngineEnv(tmp_path / "e", tmp_path / "m"), 1)
