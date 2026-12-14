"""``omnia-infer models calibrate`` (1.1, D40): it measures a downloaded text model's engine
again and prints what the listing now says; a model not ready to load is refused at once, and a
calibration that measured nothing exits 1. ``models list`` shows each text mode's speed."""

from __future__ import annotations

import json

import pytest

from omnia_infer import cli
from omnia_infer.client.schemas.values import Mode
from omnia_infer.inference.install.state.models import ModelLibrary
from omnia_infer.server.services.jobs import CalibrateStep
from tests.server.bootstrap.commands.admin.test_admin_commands import (
    _init,
    _prepare_llamacpp_cpu,
)

MODEL = "qwen3-1.7b-q4_k_m"


@pytest.fixture
def downloaded(tmp_path, capsys, monkeypatch):
    """A home with llama.cpp prepared for the CPU and the model's GGUF said to be on disk."""
    _init(tmp_path, capsys)
    _prepare_llamacpp_cpu(tmp_path)
    monkeypatch.setattr(ModelLibrary, "is_present",
                        lambda self, model_id, variant, folder: model_id == MODEL)
    return tmp_path


def _measuring(monkeypatch, outcome: str) -> list:
    """``CalibrateStep`` with no engine behind it: records a measurement, or none."""
    calls = []

    async def calibrate(self):
        calls.append((self.engine, self.mode, self.model_id, self.refresh))
        if outcome == "measured":
            device = self.estimator.device_key(Mode(self.mode), self.env)
            self.book.record(self.engine, self.mode, device, measured_tps=12.0,
                             estimated_tps=24.0, model_id=self.model_id)
        return outcome

    monkeypatch.setattr(CalibrateStep, "_calibrate", calibrate)
    return calls


def test_calibrate_prints_the_measured_speed(downloaded, capsys, monkeypatch):
    calls = _measuring(monkeypatch, "measured")
    code = cli.main(["models", "calibrate", MODEL, "--mode", "cpu", "--home", str(downloaded)])
    out = capsys.readouterr().out
    assert code == 0, out
    assert calls == [("llamacpp", "cpu", MODEL, True)]
    assert f"calibrate {MODEL} (cpu): about " in out and "(measured)" in out


def test_a_calibration_that_measured_nothing_exits_1(downloaded, capsys, monkeypatch):
    _measuring(monkeypatch, "skipped")
    code = cli.main(["models", "calibrate", MODEL, "--mode", "cpu", "--home", str(downloaded)])
    assert code == 1
    # After the job's progress line: the failure's JSON line.
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["code"] == "not_measured"


def test_a_model_not_downloaded_is_refused_at_once(tmp_path, capsys, monkeypatch):
    calls = _measuring(monkeypatch, "measured")
    _init(tmp_path, capsys)
    code = cli.main(["models", "calibrate", MODEL, "--mode", "cpu", "--home", str(tmp_path)])
    assert code == 1 and calls == []
    assert json.loads(capsys.readouterr().out.splitlines()[0])["code"] == "model_not_installed"


def test_list_shows_each_text_mode_s_speed(downloaded, capsys):
    assert cli.main(["models", "list", "--home", str(downloaded), "--kind", "text",
                     "--mode", "cpu"]) == 0
    line = capsys.readouterr().out.split(MODEL, 1)[1].splitlines()[1]
    assert "tokens/s (estimated)" in line
