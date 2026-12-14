"""``CalibrationBook``: what calibration measured, per engine, mode and device, written whole
and atomically; an unreadable, missing or older file reads as empty; a later version's unknown
keys survive a write."""

from __future__ import annotations

import json

import pytest

from omnia_infer.inference.install.state import Calibration, CalibrationBook


def test_a_record_is_read_back_as_an_efficiency(tmp_path):
    book = CalibrationBook(tmp_path / "state" / "calibration.json")
    assert book.efficiency("llamacpp", "gpu", "apple m4") is None
    book.record("llamacpp", "gpu", "apple m4", measured_tps=28.0, estimated_tps=40.0,
                model_id="qwen3-1.7b-q4_k_m")
    assert book.efficiency("llamacpp", "gpu", "apple m4") == pytest.approx(0.7)
    assert book.efficiency("llamacpp", "cpu", "apple m4") is None
    entry = book.read()["llamacpp|gpu|apple m4"]
    assert entry.model_id == "qwen3-1.7b-q4_k_m" and entry.measured_at


def test_the_latest_measurement_replaces_the_one_before(tmp_path):
    book = CalibrationBook(tmp_path / "calibration.json")
    book.record("llamacpp", "cpu", "cpu x86 64", measured_tps=8, estimated_tps=16, model_id="a")
    book.record("llamacpp", "cpu", "cpu x86 64", measured_tps=12, estimated_tps=16,
                model_id="b")
    assert book.efficiency("llamacpp", "cpu", "cpu x86 64") == pytest.approx(0.75)
    assert len(book.read()) == 1
    assert not (tmp_path / "calibration.tmp").exists()


def test_a_second_book_on_the_same_file_sees_a_new_record(tmp_path):
    path = tmp_path / "calibration.json"
    reader, writer = CalibrationBook(path), CalibrationBook(path)
    assert reader.efficiency("vllm", "gpu", "nvidia rtx a5000") is None
    writer.record("vllm", "gpu", "nvidia rtx a5000", measured_tps=30, estimated_tps=60,
                  model_id="m")
    assert reader.efficiency("vllm", "gpu", "nvidia rtx a5000") == pytest.approx(0.5)


@pytest.mark.parametrize("text", [
    "not json", "[]", json.dumps({"entries": {}}), json.dumps({"version": 0, "entries": {}}),
    json.dumps({"version": 1, "entries": []}),
])
def test_an_unreadable_or_older_file_reads_as_empty_and_is_rewritten(tmp_path, text):
    path = tmp_path / "calibration.json"
    path.write_text(text, encoding="utf-8")
    book = CalibrationBook(path)
    assert book.read() == {}
    book.record("llamacpp", "gpu", "d", measured_tps=1, estimated_tps=2, model_id="m")
    assert book.efficiency("llamacpp", "gpu", "d") == pytest.approx(0.5)


def test_a_later_version_s_keys_survive_and_a_bad_entry_costs_only_itself(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"version": 2, "future": True, "entries": {
        "llamacpp|gpu|good": {"measured_tps": 10, "estimated_tps": 20},
        "llamacpp|gpu|bad": {"measured_tps": "fast"}}}), encoding="utf-8")
    book = CalibrationBook(path)
    assert set(book.read()) == {"llamacpp|gpu|good"}
    book.record("mlx", "gpu", "apple m4", measured_tps=3, estimated_tps=4, model_id="m")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["future"] is True and data["version"] == 2
    assert set(data["entries"]) == {"llamacpp|gpu|good", "llamacpp|gpu|bad", "mlx|gpu|apple m4"}


def test_a_meaningless_entry_has_no_efficiency():
    assert Calibration(0.0, 10.0, "m", "").efficiency is None
    assert Calibration(5.0, 0.0, "m", "").efficiency is None
