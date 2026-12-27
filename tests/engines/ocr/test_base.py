"""``OcrEngine``: ``OMNIA_INFER_OCR_READER`` still says whether what the system brings may read a
page (1.6's knob), whatever the engines are."""

from __future__ import annotations

import logging

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.launch import EngineEnv, ServedModel
from omnia_infer.engines.ocr.base import OcrEngine

_ENV = Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("discrete", 32768))


class _Model(OcrEngine):
    registry_name, worker = "a_model", "Reader"
    builds = (PlatformBuild.locked(Mode.CPU, "a_model"),)


class _System(_Model):
    registry_name, native = "the_system", True


@pytest.mark.parametrize("asked, system_reads", [
    (None, True), ("auto", True), ("native", True), ("model", False)])
def test_whether_the_system_s_own_may_read(monkeypatch, asked, system_reads):
    monkeypatch.delenv("OMNIA_INFER_OCR_READER", raising=False)
    if asked:
        monkeypatch.setenv("OMNIA_INFER_OCR_READER", asked)
    support = _System().support(Mode.CPU, _ENV)
    assert support.supported is system_reads
    assert system_reads or "OMNIA_INFER_OCR_READER=model" in support.reason
    assert _Model().support(Mode.CPU, _ENV).supported


@pytest.mark.parametrize("engine, asked, said", [
    (_Model, "native", True), (_Model, "auto", False), (_System, "native", False)])
def test_a_model_that_reads_where_the_system_s_own_was_asked_for_says_so(
        monkeypatch, caplog, tmp_path, engine, asked, said):
    monkeypatch.setenv("OMNIA_INFER_OCR_READER", asked)
    with caplog.at_level(logging.WARNING):
        engine().launch(ServedModel(id="m", kind="ocr", mode="cpu"),
                        Device("cpu", 0, "CPU", 0),
                        EngineEnv(tmp_path / "env", tmp_path), 9000)
    assert ("no native reader runs here" in caplog.text) is said
