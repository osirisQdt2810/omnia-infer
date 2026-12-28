"""``FasterWhisperEngine``: what it runs on and in which numbers, and the CUDA library it needs."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.launch import EngineEnv, ServedModel
from omnia_infer.engines.stt.backends.faster_whisper.engine import FasterWhisperEngine
from tests.engines.launches import told


def _launch(backend="cpu", **options):
    env = EngineEnv(Path("/h/env"), Path("/h/models"), library_dirs=("/h/cuda",))
    model = ServedModel(id="w", kind="stt", mode="cpu", options={"model": "w", **options})
    return FasterWhisperEngine().launch(model, Device(backend, 0, "x", 0), env, 8123)


@pytest.mark.parametrize("backend, asked, device, numbers", [
    ("cpu", "auto", "cpu", "int8"), ("nvidia", "auto", "cuda", "float16"),
    ("cpu", "float32", "cpu", "float32"), ("nvidia", "int8", "cuda", "int8"),
    ("apple", "auto", "cpu", "int8")])
def test_it_is_told_its_device_and_in_which_numbers_to_run(backend, asked, device, numbers):
    settings = told(_launch(backend, compute_type=asked))[1]
    assert (settings["device"], settings["compute_type"]) == (device, numbers)


def test_the_folders_its_plan_filled_are_on_the_library_path():
    assert _launch("nvidia").library_dirs == ("/h/cuda",)


@pytest.mark.parametrize("options, said", [
    ({"compute_type": "int4"}, "compute_type must be one of auto, int8"),
    ({"beam_size": 0}, "beam_size must be 1 or more"),
    ({"cpu_threads": -1}, "cpu_threads must be 0 or more")])
def test_bad_options_reach_the_operator_as_a_config_error(options, said):
    with pytest.raises(ConfigError, match=said):
        _launch(**options)


@pytest.mark.parametrize("system, needs", [("linux", 1), ("windows", 1), ("macos", None)])
def test_on_cuda_it_needs_cublas_too(system, needs):
    env = Environment(Platform(system, "arm64" if system == "macos" else "x86_64",
                               "metal" if system == "macos" else "cuda"),
                      MemoryModel("discrete", 65536, {"gpu0": 24564}), cuda_driver="12.8")
    engine = FasterWhisperEngine()
    assert engine.support(Mode.CPU, env).supported
    names = [type(step).__name__ for step in engine.requirements(Mode.GPU, env).steps]
    assert names == ([] if needs is None else
                     ["PythonRequirement", "PipLockRequirement", "GpuLibsRequirement"])
