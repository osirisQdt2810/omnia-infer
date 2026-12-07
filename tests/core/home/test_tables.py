from __future__ import annotations

import pytest

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home.tables import DevicesStore, SelectionStore


def test_writing_then_reading_round_trips(tmp_path):
    store = SelectionStore(tmp_path / "config.toml")
    table = {"text": {"model": "qwen3-4b", "mode": "gpu"},
            "stt": [{"model": "whisper-small.en", "mode": "cpu"}]}
    store.write(table)
    assert store.read() == table


def test_writing_keeps_every_other_section(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[server]\nport = 8721\n\n[devices]\nprobe = "cpu"\n', encoding="utf-8")
    store = SelectionStore(config)
    store.write({"text": {"model": "m", "mode": "cpu"}})
    text = config.read_text(encoding="utf-8")
    assert "[server]" in text and "port = 8721" in text
    assert "[devices]" in text and 'probe = "cpu"' in text
    assert "[selection]" in text


def test_a_second_write_replaces_the_first(tmp_path):
    store = SelectionStore(tmp_path / "config.toml")
    store.write({"text": {"model": "a", "mode": "cpu"}})
    store.write({"text": {"model": "b", "mode": "gpu"}})
    assert store.read() == {"text": {"model": "b", "mode": "gpu"}}


def test_no_file_reads_as_empty(tmp_path):
    store = SelectionStore(tmp_path / "config.toml")
    assert store.read() == {}


class TestDevicesExclusive:
    """``[devices] exclusive``: on unless the operator writes ``false``."""

    def test_it_is_on_by_default(self, tmp_path):
        assert DevicesStore(tmp_path / "config.toml").exclusive() is True

    def test_the_operator_can_turn_it_off(self, tmp_path):
        config = tmp_path / "config.toml"
        config.write_text("[devices]\nexclusive = false\n", encoding="utf-8")
        assert DevicesStore(config).exclusive() is False

    def test_anything_but_true_or_false_is_a_config_error(self, tmp_path):
        config = tmp_path / "config.toml"
        config.write_text('[devices]\nexclusive = "no"\n', encoding="utf-8")
        with pytest.raises(ConfigError, match="exclusive"):
            DevicesStore(config).exclusive()
