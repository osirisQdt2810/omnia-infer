"""``AppleVisionEngine``: on an Apple silicon Mac only, with a lock that holds nothing of another
engine, and nothing told to its worker but the model."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.engines.launch import EngineEnv, ServedModel
from omnia_infer.engines.ocr.backends.apple_vision.engine import AppleVisionEngine
from omnia_infer.engines.registry import ENGINES
from omnia_infer.library.install.env import LockSelector


def test_it_is_an_ocr_engine_of_its_own():
    assert ENGINES.get("apple_vision") is AppleVisionEngine
    assert AppleVisionEngine.kind is Kind.OCR


@pytest.mark.parametrize("platform, there", [
    (Platform("macos", "arm64", "metal"), True), (Platform("macos", "x86_64", "cpu"), False),
    (Platform("linux", "x86_64", "cuda"), False), (Platform("windows", "x86_64", "cuda"), False)])
def test_only_an_apple_silicon_mac_has_it(platform, there):
    env = Environment(platform, MemoryModel("unified", 16384))
    assert AppleVisionEngine().support(Mode.CPU, env).supported is there
    assert not AppleVisionEngine().support(Mode.GPU, env).supported


def test_its_lock_holds_macos_s_frameworks_and_the_page_s_decoders_only():
    lock = LockSelector().path_for("apple_vision", "macos", "arm64", "cpu").read_text("utf-8")
    packages = {line.partition("==")[0] for line in lock.splitlines() if line[:1].isalpha()}
    assert {"pyobjc-framework-vision", "pyobjc-framework-quartz", "pillow",
            "pypdfium2"} <= packages
    assert all(name.startswith("pyobjc") or name in ("pillow", "pypdfium2") for name in packages)


def test_the_worker_is_told_its_model_and_nothing_else(tmp_path):
    env, cpu = EngineEnv(tmp_path / "env", tmp_path / "models"), Device("cpu", 0, "CPU", 0)
    launch = AppleVisionEngine().launch(ServedModel(id="pp-ocrv6-small", kind="ocr", mode="cpu"),
                                        cpu, env, 8123)
    assert launch.argv[1:4] == ("-m", "omnia_infer.engines.worker",
                                "omnia_infer.engines.ocr.backends.apple_vision.worker:"
                                "AppleVisionReader")
    assert "--settings" not in launch.argv
