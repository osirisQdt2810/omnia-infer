"""``NativeKv``: the guarded import of the Rust KV keys and index (D43): the switch that turns it
off, a missing or broken module reading as None, one import a process, and what it says it
runs."""

from __future__ import annotations

import logging
import sys
import types

import pytest

from omnia_infer.core.native import NativeKv


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    """Every test imports afresh, and leaves the next to do so."""
    monkeypatch.delenv(NativeKv.ENV, raising=False)
    NativeKv.forget()
    yield
    NativeKv.forget()


def _installed(monkeypatch, module) -> None:
    monkeypatch.setitem(sys.modules, NativeKv.MODULE, module)


def test_an_installed_module_is_loaded_once(monkeypatch, caplog):
    module = types.ModuleType(NativeKv.MODULE)
    _installed(monkeypatch, module)
    with caplog.at_level(logging.INFO, logger="omnia_infer.core.native"):
        assert NativeKv.load() is module
        assert NativeKv.load() is module
    assert NativeKv.implementation() == "native"
    assert [r.getMessage() for r in caplog.records] == ["KV keys and index: native"]


def test_the_switch_turns_it_off(monkeypatch):
    _installed(monkeypatch, types.ModuleType(NativeKv.MODULE))
    monkeypatch.setenv(NativeKv.ENV, "0")
    assert NativeKv.load() is None and NativeKv.implementation() == "python"


def test_any_other_switch_value_leaves_it_on(monkeypatch):
    module = types.ModuleType(NativeKv.MODULE)
    _installed(monkeypatch, module)
    monkeypatch.setenv(NativeKv.ENV, "1")
    assert NativeKv.load() is module


def test_a_missing_module_reads_as_none(monkeypatch):
    monkeypatch.setitem(sys.modules, NativeKv.MODULE, None)  # import raises ImportError
    assert NativeKv.load() is None and NativeKv.implementation() == "python"


def test_a_broken_module_reads_as_none_and_says_why(monkeypatch, caplog):
    def broken(name, *args, **kwargs):
        raise OSError("bad ELF header")

    monkeypatch.setattr("importlib.import_module", broken)
    with caplog.at_level(logging.WARNING, logger="omnia_infer.core.native"):
        assert NativeKv.load() is None
    assert "bad ELF header" in caplog.text and "Python KV index" in caplog.text
