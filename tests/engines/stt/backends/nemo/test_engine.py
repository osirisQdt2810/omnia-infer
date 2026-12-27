"""``NemoEngine``: NeMo on a CUDA GPU (1.5, D50). Its one build, its plan, and what its worker is
told."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.engines.builds.requirements import PipLockRequirement, PythonRequirement
from omnia_infer.engines.stt.backends.nemo.engine import NemoEngine
from tests.engines.launches import told

LINUX = Environment(Platform("linux", "x86_64", "cuda"),
                    MemoryModel("discrete", 65536, {"gpu0": 24564}), cuda_driver="12.6")
WINDOWS = Environment(Platform("windows", "x86_64", "cuda"),
                      MemoryModel("discrete", 65536, {"gpu0": 24564}), cuda_driver="12.6")
MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))
GPU = Device(backend="nvidia", index=0, name="RTX A5000", memory_total_mib=24564)


def test_its_worker_is_told_the_live_window_and_downloads_nothing(tmp_path):
    model = ServedModel(id="nemotron", kind="stt", mode="gpu", options={"model": "nemotron/nemo"},
                        additional_config={"stt.nemo": {"stream_context": [70, 6]}})
    launch = NemoEngine().launch(model, GPU, EngineEnv(tmp_path / "e", tmp_path / "m"), 8123)
    assert told(launch)[1]["stream_context"] == [70, 6]
    assert dict(launch.env) == {"HF_HUB_OFFLINE": "1"}



def test_gpu_on_linux_cuda_is_its_only_build():
    engine = NemoEngine()
    assert engine.support(Mode.GPU, LINUX).supported
    for mode, env in ((Mode.CPU, LINUX), (Mode.GPU, WINDOWS), (Mode.GPU, MAC)):
        assert engine.support(mode, env).reason_code == "no_build"


def test_its_plan_is_python_3_12_then_its_cuda_lock():
    steps = NemoEngine().requirements(Mode.GPU, LINUX).steps
    assert [type(s) for s in steps] == [PythonRequirement, PipLockRequirement]
    assert (steps[1].engine, steps[1].accelerator) == ("nemo", "cuda")
