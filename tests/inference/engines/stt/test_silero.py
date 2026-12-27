"""``SileroEngine`` (1.7, D52): the voice-activity worker's command line, its detector from
``OMNIA_INFER_VAD_DETECTOR``, and a CPU build on every platform from ``sentence_onnx``'s lock."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.devices.probe import Device
from omnia_infer.inference.catalog import ModelCatalog
from omnia_infer.inference.engines.base import ENGINES
from omnia_infer.inference.engines.launch import EngineEnv, ServedModel
from omnia_infer.inference.engines.requirements import PipLockRequirement
from omnia_infer.inference.engines.stt.silero import SileroEngine
from tests.inference.catalog.offer.test_availability import (
    linux_a5000x8_glibc235,
    mac_m4_16gb,
    win_rtx3060_12gb,
)

DEVICE = Device(backend="cpu", index=0, name="CPU", memory_total_mib=0)


def _launch(tmp_path):
    env = EngineEnv(tmp_path / "env", tmp_path / "models")
    return env, SileroEngine().launch(ServedModel(id="silero-vad", kind="vad", mode="cpu"),
                                      DEVICE, env, 8123)


def test_it_is_the_vad_kind_s_engine_and_the_catalog_s_model_runs_on_it():
    assert ENGINES.get("silero") is SileroEngine
    assert SileroEngine.kind is Kind.VAD
    (model,) = ModelCatalog().of_kind(Kind.VAD)
    assert (model.id, model.licence, model.variants[0].engine) == ("silero-vad", "MIT", "silero")


def test_the_worker_listens_with_the_weights_where_a_fetch_puts_them(tmp_path, monkeypatch):
    monkeypatch.delenv("OMNIA_INFER_VAD_DETECTOR", raising=False)
    env, launch = _launch(tmp_path)
    assert launch.argv == (
        str(env.python), "-m", "omnia_infer.workers.vad",
        "--model-dir", str(tmp_path / "models" / "vad" / "silero-vad"),
        "--model-id", "silero-vad", "--detector", "auto",
        "--host", "127.0.0.1", "--port", "8123")
    monkeypatch.setenv("OMNIA_INFER_VAD_DETECTOR", "silero")
    argv = _launch(tmp_path)[1].argv
    assert argv[argv.index("--detector") + 1] == "silero"


@pytest.mark.parametrize("profile", [mac_m4_16gb, win_rtx3060_12gb, linux_a5000x8_glibc235])
def test_every_platform_runs_it_on_its_cpu(profile):
    env = profile()
    assert SileroEngine().support(Mode.CPU, env).supported
    locks = [step for step in SileroEngine().requirements(Mode.CPU, env).steps
             if isinstance(step, PipLockRequirement)]
    assert [(lock.engine, lock.accelerator) for lock in locks] == [("sentence_onnx", "cpu")]
    assert not SileroEngine().support(Mode.GPU, env).supported
