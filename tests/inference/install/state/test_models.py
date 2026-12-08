"""``ModelLibrary`` keeps weights only: a model's env is its engine's (``InstallRecord``)."""

from __future__ import annotations

import json

from omnia_infer.inference.install.state.models import LibraryEntry, ModelLibrary


def test_a_0_7_4_file_reads_with_its_per_model_prepared_fields_ignored(tmp_path):
    path = tmp_path / "library.json"
    path.write_text(json.dumps({"whisper-small": {
        "prepared_modes": ["cpu"], "weights_present": True, "weights_mib": 466,
        "engines": ["faster_whisper"]}}), encoding="utf-8")
    library = ModelLibrary(path)

    assert library.entry("whisper-small") == LibraryEntry(True, 466)

    library.mark_weights("whisper-base", present=True, weights_mib=140)
    assert "prepared_modes" not in path.read_text(encoding="utf-8")


def test_removing_weights_keeps_a_tracked_model_and_never_adds_one(tmp_path):
    library = ModelLibrary(tmp_path / "library.json")
    library.mark_weights("m", present=True, weights_mib=10)

    library.remove_weights("m")
    library.remove_weights("never-fetched")

    assert library.entry("m") == LibraryEntry(False, 0) and library.tracks("m")
    assert not library.tracks("never-fetched")
