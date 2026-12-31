"""The speech entries. Whisper (0.20, D35): every id keeps its faster-whisper variant first and
unchanged, and gets a pinned MLX variant for Apple silicon's GPU within the size cap. 1.2 (D45,
D46): Distil-Whisper, Parakeet, Moonshine and the phoneme recognisers, each on its engines, with
its capabilities; no Canary."""

from __future__ import annotations

import re

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.library.catalog.entries.audio.stt import SPEECH_MODELS
from omnia_infer.library.catalog.offer.recommender import ModeBudget, Recommender

_SHA256 = re.compile(r"[0-9a-f]{64}")
_REVISION = re.compile(r"/resolve/[0-9a-f]{40}/")
#: The cap (D35): speech beside a 4B chat model (3900 MiB) on a 16 GB Mac declares at most this,
#: both within Metal's default working set there (about 10.7 GiB); large-v3 (8-bit) measured it.
_CAP_MIB = 3300
MLX_IDS = {"whisper-tiny", "whisper-tiny.en", "whisper-base", "whisper-base.en",
           "whisper-small", "whisper-small.en", "whisper-medium", "whisper-medium.en",
           "whisper-large-v3", "whisper-large-v3-turbo"}


WHISPER = [s for s in SPEECH_MODELS if s.family in ("Whisper", "Distil-Whisper")]
BY_ID = {s.id: s for s in SPEECH_MODELS}


def _mlx(spec):
    return next((v for v in spec.variants if v.engine == "mlx_whisper"), None)


@pytest.mark.parametrize("spec", WHISPER, ids=lambda s: s.id)
def test_faster_whisper_stays_first_and_serves_both_modes_everywhere(spec):
    first = spec.variants[0]
    assert first.engine == "faster_whisper"
    assert first.modes == (Mode.CPU, Mode.GPU)
    assert first.platforms == (PlatformPattern.ANY,)
    assert all("/" not in asset.path for asset in first.assets)


def test_the_ids_with_an_mlx_variant_are_the_decided_set():
    assert {spec.id for spec in SPEECH_MODELS if _mlx(spec)} == MLX_IDS | {
        "distil-whisper-large-v3", "distil-whisper-medium.en"}


@pytest.mark.parametrize("spec", [s for s in SPEECH_MODELS if s.id in MLX_IDS],
                         ids=lambda s: s.id)
def test_each_mlx_variant_is_apple_gpu_only_pinned_and_apart(spec):
    variant = _mlx(spec)
    assert variant.modes == (Mode.GPU,)
    assert variant.platforms == (PlatformPattern("macos", "arm64", "metal"),)
    assert sorted(a.name for a in variant.assets)[0] == "config.json"
    assert len(variant.assets) == 2
    for asset in variant.assets:
        assert _REVISION.search(asset.url), asset.url
        assert asset.url.startswith("https://huggingface.co/mlx-community/")
        assert asset.size > 0
        assert _SHA256.fullmatch(asset.sha256)
        assert asset.path == f"mlx/{asset.name}"
    assert 0 < variant.fit[Mode.GPU].needs_mib <= _CAP_MIB


def test_large_v3_runs_eight_bit_on_the_mac():
    large = next(s for s in SPEECH_MODELS if s.id == "whisper-large-v3")
    assert all("/mlx-community/whisper-large-v3-mlx-8bit/" in a.url for a in _mlx(large).assets)


def test_the_1_2_models_are_the_decided_set_and_no_canary():
    assert set(BY_ID) - {s.id for s in WHISPER} == {
        "parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v3", "moonshine-tiny", "moonshine-base",
        "wav2vec2-phonemes-large", "nemotron-speech-streaming-en-0.6b", "tinyasr-en-es-it-pt"}
    assert not any("canary" in model_id for model_id in BY_ID)


@pytest.mark.parametrize("spec", SPEECH_MODELS, ids=lambda s: s.id)
def test_capabilities_say_what_a_request_can_use(spec):
    if spec.family == "Whisper" or spec.id == "distil-whisper-small.en":
        assert spec.capabilities == ("prompt", "word_timestamps", "score")
    elif spec.family == "Distil-Whisper":
        # The bench measured a prompt hurting Distil medium.en and large-v3; every Whisper
        # decoder scores candidate transcripts (1.3).
        assert spec.capabilities == ("word_timestamps", "score")
    elif spec.family == "Parakeet":
        # Both stream (1.5, D50): v2 English, v3 its 25 European languages, never Vietnamese.
        assert spec.capabilities == ("word_timestamps", "stream")
        assert spec.stream_languages[:1] == ("en",) or "en" in spec.stream_languages
        assert "vi" not in spec.stream_languages
    elif spec.family == "Nemotron Speech":
        # Live and whole on NeMo, English only (1.5, D50).
        assert spec.capabilities == ("word_timestamps", "stream")
        assert spec.stream_languages == ("en",)
    elif spec.family == "TinyASR":
        # A prompt is text whose words it listens for (D55).
        assert spec.capabilities == ("prompt", "word_timestamps")
    elif spec.family == "Moonshine":
        assert spec.capabilities == ()
    else:
        # The sound recogniser scores candidates by their phonemes (1.4, D49).
        assert spec.capabilities == ("phonemes", "score")
    assert spec.licence
    assert bool(spec.stream_languages) == ("stream" in spec.capabilities)


@pytest.mark.parametrize("model_id", ["distil-whisper-large-v3", "distil-whisper-medium.en",
                                      "distil-whisper-small.en"])
def test_distil_whisper_is_english_forced_and_large_v3_too_slow_on_a_cpu(model_id):
    spec = BY_ID[model_id]
    assert spec.language == "en"
    assert all(v.options == {"language": "en"} for v in spec.variants)
    assert spec.variants[0].fit[Mode.CPU].viable is (model_id != "distil-whisper-large-v3")


@pytest.mark.parametrize("version", ["v2", "v3"])
def test_parakeet_is_mlx_on_the_gpu_first_then_int8_on_the_cpu(version):
    spec = BY_ID[f"parakeet-tdt-0.6b-{version}"]
    gpu, cpu = spec.variants
    assert (gpu.engine, gpu.modes, cpu.engine, cpu.modes) == (
        "parakeet_mlx", (Mode.GPU,), "sherpa_onnx", (Mode.CPU,))
    assert all(a.path.startswith("mlx/") for a in gpu.assets)
    assert all(a.path.startswith("onnx/") for a in cpu.assets)
    assert cpu.additional_config == {"stt.sherpa_onnx": {"model_type": "nemo_transducer"}}
    assert (spec.language == "en") is (version == "v2")


@pytest.mark.parametrize("size", ["tiny", "base"])
def test_moonshine_is_cpu_only_on_a_mac(size):
    (variant,) = BY_ID[f"moonshine-{size}"].variants
    assert (variant.engine, variant.modes) == ("sherpa_onnx", (Mode.CPU,))
    assert variant.platforms == (PlatformPattern("macos", "arm64"),)
    assert variant.additional_config["stt.sherpa_onnx"]["model_type"] == "moonshine"


def test_tinyasr_is_an_extra_from_its_makers_on_a_processor_everywhere():
    (variant,) = BY_ID["tinyasr-en-es-it-pt"].variants
    assert (variant.engine, variant.modes) == ("tinyasr", (Mode.CPU,))
    assert set(variant.platforms) == {
        PlatformPattern("macos", "arm64"), PlatformPattern("linux", "x86_64"),
        PlatformPattern("windows", "x86_64")}
    assert all(_REVISION.search(a.url) and a.url.startswith(
        "https://huggingface.co/TelegramMessenger/TinyASR/") for a in variant.assets)


@pytest.mark.parametrize("mib", [100, 250, 300, 1000, 16000])
def test_whisper_stays_what_a_machine_starts_with_whatever_its_memory(mib):
    fits = [(spec, variant.fit[Mode.CPU]) for spec in SPEECH_MODELS for variant in spec.variants
            if Mode.CPU in variant.modes]

    assert Recommender.default(fits, ModeBudget("cpu", mib)).family == "Whisper"


def test_the_phoneme_model_carries_the_g2p_dictionary_and_an_english_mask():
    (variant,) = BY_ID["wav2vec2-phonemes-large"].variants
    assert (variant.engine, variant.modes) == ("wav2vec2_onnx", (Mode.CPU,))
    paths = {a.path for a in variant.assets}
    assert {"vocab.json", "config.json", "g2p/cmudict.dict"} <= paths
    table = variant.additional_config["stt.wav2vec2_onnx"]
    assert table.get("model_file", "onnx/model_quantized.onnx") in paths
    assert {"s", "ɜː", "oʊ", "θ"} <= set(table["masks"]["en"])
    assert table["inventory"] == "espeak-ipa" and table["g2p_voices"] == {"en": "en-us"}


def test_an_unknown_capability_is_refused():
    from omnia_infer.client.schemas.values import Kind
    from omnia_infer.library.catalog.models import ModelSpec

    with pytest.raises(ValueError, match="unknown capabilities"):
        ModelSpec(id="x", kind=Kind.STT, name="x", licence="MIT", variants=(),
                  capabilities=("telepathy",))
