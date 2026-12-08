"""Families (0.7.3): models that differ only by size share a ``family`` and are told apart by
``size_label``, so a client can show them as one card with a size picker."""

from __future__ import annotations

from collections import defaultdict

from omnia_infer.inference.catalog import ModelCatalog

CATALOG = ModelCatalog()


def _families() -> dict[str, list]:
    families: dict[str, list] = defaultdict(list)
    for spec in CATALOG.models():
        families[spec.family].append(spec)
    return families


def test_every_entry_has_a_family():
    assert not [spec.id for spec in CATALOG.models() if not spec.family]


def test_sizes_within_a_family_are_unique_and_named():
    for family, specs in _families().items():
        labels = [spec.size_label for spec in specs]
        assert len(set(labels)) == len(labels), f"{family}: repeated size labels {labels}"
        if len(specs) > 1:
            assert all(labels), f"{family}: a size has no label {labels}"


def test_a_family_holds_one_kind():
    for family, specs in _families().items():
        assert len({spec.kind for spec in specs}) == 1, family


def test_a_model_alone_in_its_family_has_no_size_label_except_a_piper_voice():
    """A Piper voice is labelled by its voice, so a second voice of the family needs no relabel."""
    for family, specs in _families().items():
        if len(specs) == 1 and family != "Piper":
            assert specs[0].size_label == "", family


def test_the_families_a_learner_sees():
    families = _families()
    assert [s.size_label for s in families["Qwen3 Instruct"]] == ["1.7B", "4B"]
    assert {"small.en", "large-v3", "large-v3-turbo"} <= {
        s.size_label for s in families["Whisper"]}
    assert all(s.id.startswith("piper-") for s in families["Piper"])
