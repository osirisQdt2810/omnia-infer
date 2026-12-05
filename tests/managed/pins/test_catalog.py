"""The pinned models, and which one is recommended."""

from __future__ import annotations

import re

import pytest

from omnia_infer.managed.pins import ModelCatalog, ModelPin
from omnia_infer.managed.pins.catalog import MODES, PINNED_MODELS, PREFERENCE


@pytest.mark.parametrize("model", PINNED_MODELS, ids=lambda m: m.id)
def test_every_model_is_pinned_to_a_commit_a_size_a_digest_and_a_licence(model):
    assert re.fullmatch(r"[0-9a-f]{40}", model.commit)
    assert re.fullmatch(r"[0-9a-f]{64}", model.sha256) and model.size > 100_000_000
    assert model.licence and model.needs_mib * 1024 * 1024 > model.size
    assert model.asset.url == (f"https://huggingface.co/{model.repo}/resolve/{model.commit}/"
                               f"{model.file}")


def test_every_mode_prefers_only_pinned_models():
    known = {m.id for m in PINNED_MODELS}
    assert set(PREFERENCE) == set(MODES)
    for ids in PREFERENCE.values():
        assert set(ids) <= known


def _pin(id, needs):
    return ModelPin(id=id, repo="r/r", commit="0" * 40, file=f"{id}.gguf", size=1, sha256="0" * 64,
                    licence="MIT", needs_mib=needs)


CATALOG = ModelCatalog([_pin("big", 6000), _pin("small", 2000)],
                       {"cpu": ("big", "small"), "gpu": ()})


class TestRecommending:
    def test_the_first_preferred_model_that_fits(self):
        assert CATALOG.recommended("cpu", 8000).id == "big"
        assert CATALOG.recommended("cpu", 4000).id == "small"

    def test_nothing_fits_or_the_budget_is_unknown_gives_the_smallest(self):
        assert CATALOG.recommended("cpu", 1000).id == "small"
        assert CATALOG.recommended("cpu", None).id == "small"

    def test_a_mode_with_no_models_recommends_none(self):
        assert CATALOG.recommended("gpu", 8000) is None and CATALOG.listing("gpu", 8000) == []

    def test_an_unknown_model_names_the_known_ones(self):
        with pytest.raises(KeyError, match="known: big, small"):
            CATALOG.get("huge")
