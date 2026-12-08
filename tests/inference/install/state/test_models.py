"""``ModelLibrary`` keeps weights only: a model's env is its engine's (``InstallRecord``)."""

from __future__ import annotations

import json

from omnia_infer.inference.catalog.models import ModelVariant, PinnedAsset
from omnia_infer.inference.install.state.models import LibraryEntry, ModelLibrary


def _variant(*assets: PinnedAsset) -> ModelVariant:
    return ModelVariant("llamacpp", (), assets=assets)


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


def test_weights_moved_intact_to_a_new_models_dir_read_as_present(tmp_path):
    """``--models-dir`` moved, the files moved with it: the old record still names the old
    folder, but the disk-based check finds them at the new one and refreshes the record."""
    asset = PinnedAsset("http://example/m.gguf", 10, "deadbeef")
    new_dir = tmp_path / "new" / "m"
    new_dir.mkdir(parents=True)
    (new_dir / "m.gguf").write_bytes(b"0" * 10)
    library = ModelLibrary(tmp_path / "library.json")
    library.mark_weights("m", present=True, weights_mib=0, weights_dir=tmp_path / "old" / "m")

    assert library.is_present("m", _variant(asset), new_dir) is True
    assert library.entry("m") == LibraryEntry(True, 0, str(new_dir))


def test_a_missing_or_wrong_size_file_reads_as_absent(tmp_path):
    asset = PinnedAsset("http://example/m.gguf", 10, "deadbeef")
    library = ModelLibrary(tmp_path / "library.json")
    folder = tmp_path / "m"

    assert library.is_present("m", _variant(asset), folder) is False

    folder.mkdir()
    (folder / "m.gguf").write_bytes(b"0" * 9)  # one byte short of the pinned size
    assert library.is_present("m", _variant(asset), folder) is False


def test_a_part_file_never_counts_as_present(tmp_path):
    asset = PinnedAsset("http://example/m.gguf", 10, "deadbeef")
    library = ModelLibrary(tmp_path / "library.json")
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "m.gguf.part").write_bytes(b"0" * 10)  # the pinned size, but still a .part

    assert library.is_present("m", _variant(asset), folder) is False
