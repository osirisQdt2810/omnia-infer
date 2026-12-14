"""``GatewayWorkerSelector`` (1.1, D44): the test command first, then
``OMNIA_INFER_GATEWAY_WORKER`` over ``[gateway] worker``; Python by default and whenever the
native worker cannot be had, with a warning."""

from __future__ import annotations

import logging
import sys

import pytest

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home import GatewaySettings, HomeLayout
from omnia_infer.server.bootstrap.gateway.implementations import (
    CommandGatewayWorker,
    GatewayWorker,
    GatewayWorkerSelector,
    GoGatewayWorker,
    PythonGatewayWorker,
)
from tests.server.bootstrap.gateway.implementations.test_go import Fetcher, go_worker

GO = GatewaySettings(workers=4, worker="go")
PYTHON = GatewaySettings(workers=4)
KNOB = "OMNIA_INFER_GATEWAY_WORKER"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in (KNOB, GatewayWorkerSelector.COMMAND_ENV, GoGatewayWorker.ARTIFACTS_ENV):
        monkeypatch.delenv(name, raising=False)


def selector(tmp_path, *, fetcher=None, pins=None) -> GatewayWorkerSelector:
    return GatewayWorkerSelector(HomeLayout(tmp_path / "home"), "1.1.0", go=lambda: go_worker(
        tmp_path, fetcher=fetcher, pins=pins))


def test_python_is_the_default_and_nothing_is_fetched(tmp_path):
    fetcher = Fetcher()
    worker = selector(tmp_path, fetcher=fetcher).select(PYTHON)
    assert isinstance(worker, PythonGatewayWorker) and worker.implementation == "python"
    assert worker.executable() == [sys.executable, "-m", "omnia_infer"]
    assert fetcher.urls == []


def test_the_config_selects_go_prepared(tmp_path):
    fetcher = Fetcher()
    worker = selector(tmp_path, fetcher=fetcher).select(GO)
    assert isinstance(worker, GoGatewayWorker) and len(fetcher.urls) == 1


@pytest.mark.parametrize("knob, settings, expected", [
    ("go", PYTHON, GoGatewayWorker),
    ("python", GO, PythonGatewayWorker),
    (" GO ", PYTHON, GoGatewayWorker),
    ("rust", GO, GoGatewayWorker),      # malformed: the config decides
    ("", PYTHON, PythonGatewayWorker),
])
def test_the_knob_wins_over_the_config(tmp_path, monkeypatch, knob, settings, expected):
    monkeypatch.setenv(KNOB, knob)
    assert type(selector(tmp_path).select(settings)) is expected


def test_go_forced_with_no_binary_falls_back_to_python_with_a_warning(tmp_path, monkeypatch,
                                                                       caplog):
    monkeypatch.setenv(KNOB, "go")
    with caplog.at_level(logging.WARNING):
        worker = selector(tmp_path, pins={}).select(PYTHON)
    assert isinstance(worker, PythonGatewayWorker)
    assert "the Python gateway workers serve instead" in caplog.text
    assert "no native gateway worker is built" in caplog.text


def test_a_failed_fetch_falls_back_to_python(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        worker = selector(tmp_path, fetcher=Fetcher(status=404)).select(GO)
    assert isinstance(worker, PythonGatewayWorker) and "could not be fetched" in caplog.text


def test_the_test_command_comes_first(tmp_path, monkeypatch):
    monkeypatch.setenv(GatewayWorkerSelector.COMMAND_ENV, '["/opt/gw", "-v"]')
    monkeypatch.setenv(KNOB, "go")
    worker = selector(tmp_path).select(GO)
    assert isinstance(worker, CommandGatewayWorker) and worker.executable() == ["/opt/gw", "-v"]


@pytest.mark.parametrize("raw", ["not json", "[]", '"/opt/gw"', "[1]"])
def test_a_malformed_test_command_is_refused(tmp_path, monkeypatch, raw):
    monkeypatch.setenv(GatewayWorkerSelector.COMMAND_ENV, raw)
    with pytest.raises(ConfigError, match="OMNIA_INFER_GATEWAY_COMMAND"):
        selector(tmp_path).select(GO)


def test_choice_reads_the_knob_then_the_config(monkeypatch):
    assert GatewayWorkerSelector.choice(GO) == "go"
    monkeypatch.setenv(KNOB, "python")
    assert GatewayWorkerSelector.choice(GO) == "python"


def test_the_abc_cannot_be_built_without_an_executable():
    with pytest.raises(TypeError):
        GatewayWorker()  # type: ignore[abstract]


def test_a_platform_with_no_release_kit_runs_python_after_one_warning(tmp_path, caplog):
    unbundled = GatewayWorkerSelector(HomeLayout(tmp_path / "home"), "1.1.0", go=lambda: (
        GoGatewayWorker(HomeLayout(tmp_path / "home"), "1.1.0", platform="linux-arm64")))
    with caplog.at_level(logging.WARNING):
        worker = unbundled.select(GO)
    assert isinstance(worker, PythonGatewayWorker)
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1 and "linux-arm64" in warnings[0].getMessage()
