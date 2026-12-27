"""``RapidOcrEngine`` (1.6, D51): what its worker is told, the reader ``OMNIA_INFER_OCR_READER``
names above all, and a CPU build on every platform from its own lock."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
from omnia_infer.core.devices.base import Device
from omnia_infer.engines.builds.requirements import PipLockRequirement
from omnia_infer.engines.ocr.backends.rapidocr.engine import RapidOcrEngine
from omnia_infer.engines.registry import ENGINES
from tests.library.catalog.offer.test_availability import (
    linux_a5000x8_glibc235,
    mac_m4_16gb,
    win_rtx3060_12gb,
)

DEVICE = Device(backend="cpu", index=0, name="CPU", memory_total_mib=0)


def _launch(tmp_path):
    env = EngineEnv(tmp_path / "env", tmp_path / "models")
    model = ServedModel(id="pp-ocrv6-small", kind="ocr", mode="cpu")
    return env, RapidOcrEngine().launch(model, DEVICE, env, 8123)


def test_it_is_the_ocr_kind_s_engine():
    assert ENGINES.get("rapidocr") is RapidOcrEngine
    assert RapidOcrEngine.kind is Kind.OCR
    assert [build.mode for build in RapidOcrEngine.builds] == [Mode.CPU]


def test_the_worker_reads_the_weights_where_a_fetch_puts_them(tmp_path, monkeypatch):
    monkeypatch.delenv("OMNIA_INFER_OCR_READER", raising=False)
    env, launch = _launch(tmp_path)
    assert launch.argv == (
        str(env.python), "-m", "omnia_infer.engines.worker",
        "omnia_infer.engines.ocr.backends.rapidocr.worker:MachineReader",
        "--model-id", "pp-ocrv6-small",
        "--model-dir", str(tmp_path / "models" / "ocr" / "pp-ocrv6-small"),
        "--setup", '{"reader":"auto"}', "--host", "127.0.0.1", "--port", "8123")


def test_the_reader_knob_reaches_the_worker(tmp_path, monkeypatch):
    monkeypatch.setenv("OMNIA_INFER_OCR_READER", "model")
    _env, launch = _launch(tmp_path)
    assert launch.argv[launch.argv.index("--setup") + 1] == '{"reader":"model"}'


@pytest.mark.parametrize("profile", [mac_m4_16gb, win_rtx3060_12gb, linux_a5000x8_glibc235])
def test_every_platform_reads_on_its_cpu_from_its_own_lock(profile):
    env = profile()
    support = RapidOcrEngine().support(Mode.CPU, env)
    assert support.supported and support.viable
    locks = [step for step in RapidOcrEngine().requirements(Mode.CPU, env).steps
             if isinstance(step, PipLockRequirement)]
    assert [(lock.engine, lock.accelerator) for lock in locks] == [("rapidocr", "cpu")]
    assert not RapidOcrEngine().support(Mode.GPU, env).supported
