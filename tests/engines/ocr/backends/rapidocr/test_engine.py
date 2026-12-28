"""``RapidOcrEngine`` (1.6, D51): a CPU build on every platform from its own lock, and what its
worker is told."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.core.devices.base import Device
from omnia_infer.engines.builds.requirements import PipLockRequirement
from omnia_infer.engines.launch import EngineEnv, ServedModel
from omnia_infer.engines.ocr.backends.rapidocr.engine import RapidOcrEngine
from omnia_infer.engines.registry import ENGINES
from tests.library.catalog.offer.test_availability import (
    linux_a5000x8_glibc235,
    mac_m4_16gb,
    win_rtx3060_12gb,
)


def test_it_is_an_ocr_engine_on_the_processor():
    assert ENGINES.get("rapidocr") is RapidOcrEngine
    assert RapidOcrEngine.kind is Kind.OCR
    assert [build.mode for build in RapidOcrEngine.builds] == [Mode.CPU]


def test_the_worker_reads_the_weights_where_a_fetch_puts_them(tmp_path):
    env, cpu = EngineEnv(tmp_path / "env", tmp_path / "models"), Device("cpu", 0, "CPU", 0)
    launch = RapidOcrEngine().launch(ServedModel(id="pp-ocrv6-small", kind="ocr", mode="cpu"),
                                     cpu, env, 8123)
    assert launch.argv == (
        str(env.python), "-m", "omnia_infer.engines.worker",
        "omnia_infer.engines.ocr.backends.rapidocr.worker:RapidOcrReader",
        "--model-id", "pp-ocrv6-small",
        "--model-dir", str(tmp_path / "models" / "ocr" / "pp-ocrv6-small"),
        "--host", "127.0.0.1", "--port", "8123")


@pytest.mark.parametrize("profile", [mac_m4_16gb, win_rtx3060_12gb, linux_a5000x8_glibc235])
def test_every_platform_reads_on_its_cpu_from_its_own_lock(profile):
    env = profile()
    support = RapidOcrEngine().support(Mode.CPU, env)
    assert support.supported and support.viable
    locks = [step for step in RapidOcrEngine().requirements(Mode.CPU, env).steps
             if isinstance(step, PipLockRequirement)]
    assert [(lock.engine, lock.accelerator) for lock in locks] == [("rapidocr", "cpu")]
    assert not RapidOcrEngine().support(Mode.GPU, env).supported
