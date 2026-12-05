"""The neutral process title, and an engine that still runs where there is none to set."""

from __future__ import annotations

import sys

import pytest

from omnia_infer.workers import titled


def _run(monkeypatch, module_main):
    monkeypatch.setitem(sys.modules, "fake_engine", type(sys)("fake_engine"))
    sys.modules["fake_engine"].main = module_main
    monkeypatch.setattr(sys, "argv", ["titled", "llm-engine", "fake_engine", "--port", "1"])
    with pytest.raises(SystemExit) as done:
        titled.main()
    return done.value.code


def test_the_engine_runs_under_the_title(monkeypatch):
    titles, argv = [], []
    monkeypatch.setattr(titled, "setproctitle", titles.append)
    assert _run(monkeypatch, lambda: argv.extend(sys.argv) or 0) == 0
    assert titles == ["llm-engine"] and argv == ["fake_engine", "--port", "1"]


def test_without_setproctitle_the_engine_runs_untitled(monkeypatch):
    """Windows: the package does not install it there."""
    ran = []
    monkeypatch.setattr(titled, "setproctitle", None)
    assert _run(monkeypatch, lambda: ran.append(sys.argv[1:]) or 0) == 0
    assert ran == [["--port", "1"]]
