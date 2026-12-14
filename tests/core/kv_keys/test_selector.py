"""``KvKeysSelector``: ``OMNIA_INFER_KV_KEYS`` picks the implementation (D43): ``auto`` takes
the wheel when it imports, ``python`` forces the oracle, ``rust`` without a wheel warns and runs
Python; a missing or broken wheel reads as absent; the env is read at every call."""

from __future__ import annotations

import logging
import sys
import types

import pytest

from omnia_infer.core.kv_keys import KvKeysSelector, PythonKvKeys, RustKvKeys


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    """Every test imports and chooses afresh, and leaves the next to do so."""
    monkeypatch.delenv("OMNIA_INFER_KV_KEYS", raising=False)
    KvKeysSelector.forget()
    yield
    KvKeysSelector.forget()


def _wheel(monkeypatch) -> types.ModuleType:
    module = types.ModuleType(KvKeysSelector.MODULE)
    monkeypatch.setitem(sys.modules, KvKeysSelector.MODULE, module)
    return module


def _no_wheel(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, KvKeysSelector.MODULE, None)  # import raises ImportError


@pytest.mark.parametrize("mode", ["", "auto", "AUTO ", "garbage"])
def test_auto_takes_the_wheel_when_it_imports(monkeypatch, mode):
    _wheel(monkeypatch)
    if mode:
        monkeypatch.setenv("OMNIA_INFER_KV_KEYS", mode)
    chosen = KvKeysSelector.selected()
    assert isinstance(chosen, RustKvKeys) and KvKeysSelector.implementation() == "rust"


def test_auto_runs_python_without_the_wheel(monkeypatch, caplog):
    _no_wheel(monkeypatch)
    with caplog.at_level(logging.WARNING):
        assert isinstance(KvKeysSelector.selected(), PythonKvKeys)
    assert caplog.text == ""  # no wheel is not a fault under auto


def test_python_is_forced_even_with_the_wheel(monkeypatch):
    _wheel(monkeypatch)
    monkeypatch.setenv("OMNIA_INFER_KV_KEYS", "python")
    assert KvKeysSelector.implementation() == "python"


def test_rust_without_the_wheel_warns_and_runs_python(monkeypatch, caplog):
    _no_wheel(monkeypatch)
    monkeypatch.setenv("OMNIA_INFER_KV_KEYS", "rust")
    with caplog.at_level(logging.WARNING):
        assert isinstance(KvKeysSelector.selected(), PythonKvKeys)
        KvKeysSelector.selected()
    assert caplog.text.count("OMNIA_INFER_KV_KEYS=rust") == 1


def test_a_broken_wheel_reads_as_absent_and_says_why(monkeypatch, caplog):
    def broken(name, *args, **kwargs):
        raise OSError("bad ELF header")

    monkeypatch.setattr("importlib.import_module", broken)
    with caplog.at_level(logging.WARNING):
        assert KvKeysSelector.wheel() is None and KvKeysSelector.implementation() == "python"
    assert "bad ELF header" in caplog.text


def test_the_env_is_read_at_every_call_and_each_choice_built_once(monkeypatch, caplog):
    _wheel(monkeypatch)
    with caplog.at_level(logging.INFO, logger="omnia_infer.core.kv_keys.selector"):
        first = KvKeysSelector.selected()
        assert KvKeysSelector.selected() is first
        monkeypatch.setenv("OMNIA_INFER_KV_KEYS", "python")
        assert KvKeysSelector.implementation() == "python"
        monkeypatch.setenv("OMNIA_INFER_KV_KEYS", "auto")
        assert KvKeysSelector.selected() is first
    assert len(caplog.records) == 2  # one line a choice
