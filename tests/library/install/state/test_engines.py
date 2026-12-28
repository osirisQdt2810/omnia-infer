"""``InstallRecord``: which engines are here, from which lock, and which one cannot run here."""

from __future__ import annotations

import json

from omnia_infer.library.install.state.engines import InstallRecord


def _record(tmp_path) -> InstallRecord:
    return InstallRecord(tmp_path / "installed.json")


def test_an_engine_that_cannot_run_here_is_not_installed_and_says_why(tmp_path):
    record = _record(tmp_path)
    record.mark_unable("apple_vision", "ImportError: no Vision")

    assert record.unable("apple_vision") == "ImportError: no Vision"
    assert record.read()["apple_vision"].modes == ()
    assert not record.is_installed("apple_vision", "cpu", "")


def test_it_may_be_tried_again_and_an_install_is_the_answer(tmp_path):
    record = _record(tmp_path)
    record.mark_unable("apple_vision", "why")
    record.may_try_again("apple_vision")
    assert "apple_vision" not in record.read()

    record.mark_unable("apple_vision", "why")
    record.mark_installed("apple_vision", "cpu", "lock", "1.8.0")
    assert record.unable("apple_vision") == ""
    record.may_try_again("apple_vision")
    assert record.is_installed("apple_vision", "cpu", "lock")


def test_only_an_unable_engine_s_entry_has_the_field(tmp_path):
    """The file reads as it did before for every engine that runs."""
    record = _record(tmp_path)
    record.mark_installed("piper", "cpu", "lock", "1.8.0")
    assert "unable" not in json.loads(record.path.read_text("utf-8"))["piper"]
    assert record.unable("piper") == record.unable("never_heard_of") == ""


def test_an_engine_takes_the_place_of_the_one_it_was_a_part_of(tmp_path):
    record = _record(tmp_path)
    record.mark_installed("rapidocr", "cpu", "old", "1.7.2")
    before = record.read()["rapidocr"]
    record.take_over("apple_vision", "rapidocr", "new")

    entry = record.read()["apple_vision"]
    assert list(record.read()) == ["apple_vision"] and entry.lock_sha256 == "new"
    assert (entry.modes, entry.installed_at, entry.env) == (("cpu",), before.installed_at,
                                                            "default")
