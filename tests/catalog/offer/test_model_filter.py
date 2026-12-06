"""``ModelFilter``: parse cases, and the offer it computes (D8)."""

from __future__ import annotations

import pytest
from omnia_infer_client.schemas.common import Kind, Mode

from omnia_infer.catalog.model_spec import ModelSpec
from omnia_infer.catalog.model_variant import ModeFit, ModelVariant
from omnia_infer.catalog.offer.model_filter import ModelFilter
from omnia_infer.config.errors import ConfigError


def _model(id_="qwen3-4b", kind=Kind.TEXT, aliases=()):
    return ModelSpec(id=id_, kind=kind, name=id_, licence="MIT", aliases=aliases,
                     variants=(ModelVariant("llamacpp", (Mode.CPU, Mode.GPU),
                                            fit={Mode.CPU: ModeFit(1), Mode.GPU: ModeFit(1)}),))


def test_empty_filter_offers_everything():
    assert ModelFilter("").offered(_model(), Mode.CPU)


def test_a_kind_and_glob_pattern():
    f = ModelFilter("text:qwen3-*")
    assert f.offered(_model("qwen3-4b"), Mode.CPU)
    assert not f.offered(_model("whisper-small.en", kind=Kind.STT), Mode.CPU)


def test_a_mode_suffix_limits_the_pattern():
    f = ModelFilter("text:*@gpu")
    assert f.offered(_model(), Mode.GPU)
    assert not f.offered(_model(), Mode.CPU)


def test_a_bare_glob_matches_any_kind():
    f = ModelFilter("qwen3-*")
    assert f.offered(_model("qwen3-4b"), Mode.CPU)


def test_an_exclude_removes_a_match():
    f = ModelFilter("-tts:piper-*")
    assert not f.offered(_model("piper-vi_VN-vais1000-medium", kind=Kind.TTS), Mode.CPU)
    assert f.offered(_model("kokoro-82m", kind=Kind.TTS), Mode.CPU)


def test_commas_and_whitespace_both_separate_patterns():
    f = ModelFilter("text:*@gpu, image:*@gpu  stt:whisper-large-*@gpu")
    assert f.offered(_model("sdxl-turbo", kind=Kind.IMAGE), Mode.GPU)
    assert f.offered(_model("whisper-large-v3", kind=Kind.STT), Mode.GPU)
    assert not f.offered(_model("whisper-small.en", kind=Kind.STT), Mode.GPU)


def test_an_unknown_kind_is_a_config_error():
    with pytest.raises(ConfigError, match="unknown kind"):
        ModelFilter("audio:foo")


def test_an_unknown_mode_is_a_config_error():
    with pytest.raises(ConfigError, match="unknown mode"):
        ModelFilter("text:foo@fast")


def test_an_alias_is_matched_too():
    f = ModelFilter("text:qwen3-4b-instruct*")
    assert f.offered(_model("new-id", aliases=("qwen3-4b-instruct-2507-q4_k_m",)), Mode.CPU)


def test_order_does_not_matter_include_then_exclude_or_the_reverse():
    assert not ModelFilter("text:* -text:qwen3-4b").offered(_model("qwen3-4b"), Mode.CPU)
    assert not ModelFilter("-text:qwen3-4b text:*").offered(_model("qwen3-4b"), Mode.CPU)


def test_unmatched_patterns_are_reported_once():
    f = ModelFilter("text:nothing-like-this-*")
    f.offered(_model("qwen3-4b"), Mode.CPU)
    assert f.unmatched_patterns() == ["text:nothing-like-this-*"]
