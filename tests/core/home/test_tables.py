from __future__ import annotations

import pytest

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home.tables import DevicesStore, QueueStore, TomlTable


def test_writing_then_reading_round_trips(tmp_path):
    table = TomlTable(tmp_path / "config.toml", "example")
    content = {"text": {"model": "qwen3-4b", "mode": "gpu"}, "names": ["a", "b"]}
    table.write(content)
    assert table.read() == content


def test_writing_keeps_every_other_section(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[server]\nport = 8721\n\n[devices]\nprobe = "cpu"\n', encoding="utf-8")
    TomlTable(config, "example").write({"key": "value"})
    text = config.read_text(encoding="utf-8")
    assert "[server]" in text and "port = 8721" in text
    assert "[devices]" in text and 'probe = "cpu"' in text
    assert "[example]" in text


def test_a_second_write_replaces_the_first(tmp_path):
    table = TomlTable(tmp_path / "config.toml", "example")
    table.write({"key": "a"})
    table.write({"key": "b"})
    assert table.read() == {"key": "b"}


def test_no_file_reads_as_empty(tmp_path):
    assert TomlTable(tmp_path / "config.toml", "example").read() == {}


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


def _devices(tmp_path, table: str = "", **environ) -> DevicesStore:
    config = tmp_path / "config.toml"
    config.write_text(f"[devices]\n{table}\n", encoding="utf-8")
    return DevicesStore(config, environ=environ)


class TestMaxGpus:
    """``max_gpus``: how many GPUs the server holds at once; the environment wins."""

    def test_it_is_one_by_default(self, tmp_path):
        assert _devices(tmp_path).max_gpus() == 1

    def test_the_config_sets_it(self, tmp_path):
        assert _devices(tmp_path, "max_gpus = 2").max_gpus() == 2

    def test_the_environment_wins_over_the_config(self, tmp_path):
        store = _devices(tmp_path, "max_gpus = 2", OMNIA_INFER_MAX_GPUS="3")
        assert store.max_gpus() == 3

    @pytest.mark.parametrize("table, environ", [("max_gpus = 0", {}), ("max_gpus = 1.5", {}),
                                                ('max_gpus = "two"', {}),
                                                ("", {"OMNIA_INFER_MAX_GPUS": "x"})])
    def test_anything_but_a_whole_number_of_one_or_more_is_a_config_error(self, tmp_path,
                                                                           table, environ):
        with pytest.raises(ConfigError, match="max_gpus"):
            _devices(tmp_path, table, **environ).max_gpus()


class TestMaxOffload:
    """``max_offload``: the largest share of a model's weights kept in system RAM."""

    def test_it_is_a_quarter_by_default(self, tmp_path):
        assert _devices(tmp_path).max_offload() == 0.25

    def test_the_config_and_then_the_environment_set_it(self, tmp_path):
        assert _devices(tmp_path, "max_offload = 0").max_offload() == 0.0
        store = _devices(tmp_path, "max_offload = 0", OMNIA_INFER_MAX_OFFLOAD="0.4")
        assert store.max_offload() == 0.4

    @pytest.mark.parametrize("table", ["max_offload = 1.5", "max_offload = -0.1",
                                       'max_offload = "lots"', "max_offload = true"])
    def test_anything_outside_zero_to_one_is_a_config_error(self, tmp_path, table):
        with pytest.raises(ConfigError, match="max_offload"):
            _devices(tmp_path, table).max_offload()


class TestLoadWait:
    def test_it_is_five_minutes_by_default(self, tmp_path):
        assert QueueStore(tmp_path / "config.toml").load_wait_seconds() == 300.0

    def test_the_config_sets_it(self, tmp_path):
        config = tmp_path / "config.toml"
        config.write_text("[queue]\nload_wait_seconds = 60\n", encoding="utf-8")
        assert QueueStore(config).load_wait_seconds() == 60.0

    def test_zero_or_a_word_is_a_config_error(self, tmp_path):
        config = tmp_path / "config.toml"
        config.write_text("[queue]\nload_wait_seconds = 0\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="load_wait_seconds"):
            QueueStore(config).load_wait_seconds()
