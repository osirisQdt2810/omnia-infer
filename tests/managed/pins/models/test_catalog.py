"""The pinned models, and the one per-mode rule that recommends them."""

from __future__ import annotations

import json
import re

import pytest

from omnia_infer.config.reader import _MODEL_ID
from omnia_infer.managed.pins import ModeBudget, ModeFit, ModelCatalog, ModelPin, PinnedAsset
from omnia_infer.managed.pins.models.catalog import KINDS, MODES
from omnia_infer.managed.pins.models.speech_models import SPEECH_MODELS, SPEECH_PREFERENCE
from omnia_infer.managed.pins.models.text_models import TEXT_MODELS, TEXT_PREFERENCE

PINS = (*TEXT_MODELS, *SPEECH_MODELS)
CATALOG = ModelCatalog()
GIB = 1024


@pytest.mark.parametrize("model", PINS, ids=lambda m: m.id)
def test_every_file_is_pinned_to_a_commit_a_size_and_a_digest(model):
    assert re.fullmatch(_MODEL_ID, model.id) and model.licence
    assert model.kind in KINDS and set(model.fit) == set(MODES)
    for asset in model.assets:
        assert re.fullmatch(r"https://huggingface\.co/[\w.-]+/[\w.-]+/resolve/[0-9a-f]{40}/.+",
                            asset.url), asset.url
        assert re.fullmatch(r"[0-9a-f]{64}", asset.sha256) and asset.size > 0
        assert asset.url.endswith("/" + asset.path)
    assert model.needs("cpu").needs_mib * 1024 * 1024 > model.size * 0.9


@pytest.mark.parametrize("model", SPEECH_MODELS, ids=lambda m: m.id)
def test_a_speech_model_is_a_whole_faster_whisper_folder(model):
    paths = {asset.path for asset in model.assets}
    assert {"config.json", "model.bin", "tokenizer.json"} <= paths
    assert model.engine == "faster_whisper"
    assert model.language == ("en" if model.id.endswith(".en") else "multilingual")


def test_the_whisper_sizes_and_large_v3_turbo_are_all_offered():
    ids = {m.id for m in SPEECH_MODELS}
    for size in ("tiny", "base", "small", "medium"):
        assert {f"whisper-{size}", f"whisper-{size}.en"} <= ids
    assert {"whisper-large-v3", "whisper-large-v3-turbo"} <= ids


def test_every_preference_names_pins_of_its_own_kind():
    preference = {**TEXT_PREFERENCE, **SPEECH_PREFERENCE}
    assert set(preference) == {(kind, mode) for kind in KINDS for mode in MODES}
    for (kind, _mode), ids in preference.items():
        assert all(CATALOG.get(i).kind == kind for i in ids)


def _entries(kind, mode, runs_on, mib, beside=0):
    return {e["id"]: e for e in CATALOG.entries(kind, mode, ModeBudget(runs_on, mib), beside)}


class TestThePerModeRule:
    def test_every_model_is_listed_in_both_modes(self):
        for kind in KINDS:
            ids = {m.id for m in CATALOG.of_kind(kind)}
            assert set(_entries(kind, "cpu", "cpu", 8 * GIB)) == ids
            assert set(_entries(kind, "gpu", "gpu", 8 * GIB)) == ids

    def test_gemma_runs_on_a_cpu_but_is_never_recommended_there(self):
        gemma = _entries("text", "cpu", "cpu", 64 * GIB)["gemma-4-26b-a4b-it"]
        assert gemma["fits"] and not gemma["viable"] and not gemma["recommended"]

    def test_gemma_is_recommended_on_a_24_gb_card_and_does_not_fit_8(self):
        assert _entries("text", "gpu", "gpu", 23 * GIB)["gemma-4-26b-a4b-it"]["recommended"]
        small = _entries("text", "gpu", "gpu", 7 * GIB)["gemma-4-26b-a4b-it"]
        assert small["fits"] is False and not small["recommended"]

    def test_large_v3_is_not_recommended_on_a_cpu_but_is_on_a_12_gb_card(self):
        assert not _entries("stt", "cpu", "cpu", 32 * GIB)["whisper-large-v3"]["recommended"]
        assert _entries("stt", "gpu", "gpu", 11 * GIB)["whisper-large-v3"]["recommended"]

    def test_a_speech_model_fits_beside_the_text_model_or_does_not(self):
        """The shared-VRAM rule: 4.7 GB of Whisper beside 3.3 GB of text in 11 GB fits; beside
        19 GB of Gemma it does not."""
        assert _entries("stt", "gpu", "gpu", 11264, 3300)["whisper-large-v3"]["fits"] is True
        assert _entries("stt", "gpu", "gpu", 11264, 19000)["whisper-large-v3"]["fits"] is False

    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("mib", [None, 2 * GIB, 8 * GIB, 23 * GIB, 128 * GIB])
    def test_exactly_one_default_per_kind_and_mode(self, kind, mode, mib):
        entries = CATALOG.entries(kind, mode, ModeBudget(mode, mib))
        assert sum(e["default"] for e in entries) == 1

    def test_the_default_follows_the_modes_preference(self):
        assert CATALOG.default("stt", "cpu", ModeBudget("cpu", 8 * GIB)).id == "whisper-small.en"
        assert CATALOG.default("stt", "gpu", ModeBudget("gpu", 11 * GIB)).id == \
            "whisper-large-v3-turbo"
        assert CATALOG.default("text", "gpu", ModeBudget("gpu", 23 * GIB)).id == \
            "gemma-4-26b-a4b-it"
        assert CATALOG.default("text", "gpu", ModeBudget("gpu", 11 * GIB)).id == \
            "qwen3-4b-instruct-2507-q4_k_m"

    def test_an_unknown_memory_gets_the_smallest_viable_model(self):
        """A Vulkan GPU says nothing about its memory: start small, never with Gemma."""
        assert CATALOG.default("text", "gpu", ModeBudget("gpu", None)).id == "qwen3-1.7b-q4_k_m"
        entries = _entries("text", "gpu", "gpu", None)
        assert all(e["fits"] is None for e in entries.values())

    def test_an_engine_that_is_not_installed_recommends_nothing(self):
        entries = CATALOG.entries("stt", "cpu", ModeBudget("cpu", 8 * GIB), usable=False)
        assert not any(e["recommended"] for e in entries)
        assert sum(e["default"] for e in entries) == 1

    def test_an_entry_has_the_documented_shape(self):
        entry = _entries("stt", "gpu", "gpu", 11 * GIB)["whisper-large-v3"]
        assert entry == {"id": "whisper-large-v3", "kind": "stt", "engine": "faster_whisper",
                         "size_mb": 3091, "needs_mib": 4700, "runs_on": "gpu", "fits": True,
                         "viable": True, "recommended": True, "default": False,
                         "present": False, "licence": "MIT", "language": "multilingual"}


class TestTheLegacyListing:
    #: 0.3's recommended_models["cpu"] on a 16 GB machine, byte for byte (the needs as 0.5
    #: counts them, with the larger context).
    GOLDEN_CPU = (
        '[{"id": "qwen3-1.7b-q4_k_m", "size_mb": 1107, "needs_mib": 2300, "fits": true, '
        '"licence": "Apache-2.0", "recommended": true}, '
        '{"id": "qwen3-4b-instruct-2507-q4_k_m", "size_mb": 2497, "needs_mib": 3900, '
        '"fits": true, "licence": "Apache-2.0", "recommended": false}]')

    def test_it_is_byte_identical_to_0_3_and_drops_gemma_on_the_cpu(self):
        assert json.dumps(CATALOG.legacy_listing("cpu", 8 * GIB)) == self.GOLDEN_CPU

    def test_it_lists_text_only_with_one_recommended(self):
        for mode in MODES:
            listing = CATALOG.legacy_listing(mode, 11 * GIB)
            assert all(CATALOG.get(m["id"]).kind == "text" for m in listing)
            assert sum(m["recommended"] for m in listing) == 1

    def test_a_big_gpu_still_recommends_what_0_3_recommended(self):
        """A 0.3 client may fetch the recommended model unasked: never Gemma's 17 GB."""
        listing = {m["id"]: m for m in CATALOG.legacy_listing("gpu", 23 * GIB)}
        assert listing["gemma-4-26b-a4b-it"]["fits"] and not listing[
            "gemma-4-26b-a4b-it"]["recommended"]
        assert listing["qwen3-4b-instruct-2507-q4_k_m"]["recommended"]

    def test_a_gpu_lists_gemma_where_it_does_not_fit(self):
        listing = {m["id"]: m for m in CATALOG.legacy_listing("gpu", 11 * GIB)}
        assert listing["gemma-4-26b-a4b-it"]["fits"] is False
        assert listing["qwen3-4b-instruct-2507-q4_k_m"]["recommended"]


def _pin(id, needs, kind="text", viable=True):
    return ModelPin(id=id, kind=kind, engine="llamacpp", licence="MIT",
                    assets=(PinnedAsset("https://example.invalid/x", 1, "0" * 64),),
                    fit={"cpu": ModeFit(needs, viable), "gpu": ModeFit(needs)})


SMALL = ModelCatalog([_pin("big", 6000), _pin("small", 2000), _pin("slow", 1000, viable=False)],
                     {("text", "cpu"): ("big", "small")})


class TestChoosing:
    def test_the_first_preferred_model_that_fits(self):
        assert SMALL.default("text", "cpu", ModeBudget("cpu", 8000)).id == "big"
        assert SMALL.default("text", "cpu", ModeBudget("cpu", 4000)).id == "small"

    def test_nothing_fits_gives_the_smallest_viable(self):
        assert SMALL.default("text", "cpu", ModeBudget("cpu", 1500)).id == "small"

    def test_pins_outside_the_preference_follow_it_smallest_first(self):
        assert [m.id for m in SMALL.ordered("text", "cpu")] == ["big", "small", "slow"]
        assert [m.id for m in SMALL.ordered("text", "gpu")] == ["slow", "small", "big"]

    def test_a_kind_with_no_models_has_no_default(self):
        assert SMALL.default("stt", "cpu", ModeBudget("cpu", 8000)) is None
        assert SMALL.entries("stt", "cpu", ModeBudget("cpu", 8000)) == []

    def test_an_unknown_model_names_the_known_ones(self):
        with pytest.raises(KeyError, match="known: big, slow, small"):
            SMALL.get("huge")
