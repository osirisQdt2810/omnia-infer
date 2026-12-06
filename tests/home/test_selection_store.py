from __future__ import annotations

from omnia_infer.home.selection_store import SelectionStore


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
