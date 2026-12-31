"""Speech-recognition models; their files are the manifest's ``[[weights]]`` rows (``WEIGHTS``,
D39), one per variant: ``<id>/ct2``, ``<id>/mlx``, ``<id>/onnx``.

Whisper (0.5, MLX since 0.20, D35): faster-whisper's CTranslate2 conversions everywhere, and
fp16 from ``mlx-community`` for Apple silicon's GPU, except large-v3, which runs 8-bit only (fp16
would need over 4 GB of unified memory; every variant stays within 3300 MiB, so it fits beside a
4B chat model on a 16 GB Mac). Its files go to ``mlx/`` inside the model's folder: both variants
write a ``config.json``.

1.2 (D45, D46) adds, on a Mac first: Distil-Whisper (the existing engines, English only, forced
by a ``language`` option where the id has no ``.en``), Parakeet TDT (MLX on the GPU, sherpa-onnx
int8 on the CPU), Moonshine (sherpa-onnx int8, CPU only) and a phoneme recogniser (wav2vec2 on
onnxruntime, CPU only), which hears sounds rather than words for the Pronunciation check's Sounds
mode. Canary-1B-flash is not offered: no public int8 export runs on sherpa-onnx. The smaller
gruut-trained phoneme model was measured and left out: a higher phoneme error rate (60% against
40% on the bench's clips) for the same memory.

Each MLX and 1.2 variant's need is the worker's measured peak footprint on an M4 (Apple's
``phys_footprint_peak``, load, a 30 s and a 90 s clip) times 1.15, rounded up to 100 MiB
(``scripts/bench/stt_models.py --check-fit`` fails a figure that is too low); a ``.en`` model
needs what its multilingual twin does. ``capabilities`` says what a request can use: ``prompt``
(Whisper's ``initial_prompt``), ``word_timestamps``, ``phonemes``, and ``score`` (1.3: every
Whisper and Distil-Whisper model scores candidate transcripts on both of its engines; 1.4, D49:
the sound recogniser scores them by their phonemes).

1.5 (D50) adds live transcription (``stream``, with the languages each streams): both Parakeet
models, and Nemotron Speech Streaming on NeMo, a CUDA GPU on Linux, the bench's fastest live
model there at the best word error rate.

TinyASR (D55) is an extra for whole sentences on any processor, one entry a model file: on a single
word it often answers with nothing, so no Whisper model gives way to it.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.library.catalog.entries.weights import WEIGHTS
from omnia_infer.library.catalog.models import ModeFit, ModelSpec, ModelVariant

#: Where the MLX variant runs: Apple silicon's GPU, nowhere else.
_APPLE_GPU = PlatformPattern("macos", "arm64", "metal")
#: What a Whisper model's request can use.
_WHISPER = ("prompt", "word_timestamps", "score")
#: An NVIDIA GPU on Linux: where NeMo runs (1.5).
_LINUX_CUDA = PlatformPattern("linux", "x86_64", "cuda")
#: The CPU on a Mac with Apple silicon: the only place the 1.2 CPU engines have a build so far.
_APPLE_CPU = PlatformPattern("macos", "arm64")
#: Every processor TinyASR is compiled for.
_ANY_CPU = (_APPLE_CPU, PlatformPattern("linux", "x86_64"), PlatformPattern("windows", "x86_64"))
#: The symbols espeak-ng's en-us voice gives (and the lv-60 recogniser knows): an English take
#: is heard in these only (``stt.wav2vec2_onnx``'s ``masks``).
_ENGLISH_PHONES = ("n", "s", "t", "ə", "l", "ɪ", "k", "d", "m", "ɛ", "ɾ", "p", "z", "ð", "f",
                   "j", "v", "b", "ɹ", "ʊ", "iː", "w", "ʌ", "ɡ", "æ", "aɪ", "ʃ", "h", "ŋ", "ɚ",
                   "eɪ", "uː", "oʊ", "θ", "aʊ", "dʒ", "ɜː", "ʒ", "tʃ", "ɔː", "ɑːɹ", "ɔːɹ",
                   "oːɹ", "ɔɪ", "ɪɹ", "ɛɹ", "ʊɹ", "aɪɚ", "əl", "ᵻ", "ɑː", "i", "ʔ", "oː")


def _whisper(name: str, *, cpu: ModeFit, gpu: ModeFit, mlx_mib: int) -> ModelSpec:
    """``whisper-<name>``: faster-whisper's variant, and the MLX one needing ``mlx_mib``. The
    MLX files go to ``mlx/`` inside the model's folder (its ``[[weights]]`` row's ``folder``),
    apart from faster-whisper's: both write ``config.json``."""
    model_id = f"whisper-{name}"
    faster_whisper = ModelVariant(engine="faster_whisper", modes=(Mode.CPU, Mode.GPU),
                                  assets=WEIGHTS[f"{model_id}/ct2"],
                                  fit={Mode.CPU: cpu, Mode.GPU: gpu})
    mlx = ModelVariant(engine="mlx_whisper", modes=(Mode.GPU,), platforms=(_APPLE_GPU,),
                       assets=WEIGHTS[f"{model_id}/mlx"], fit={Mode.GPU: ModeFit(mlx_mib)})
    return ModelSpec(
        id=model_id, kind=Kind.STT, name=f"Whisper {name}", licence="MIT",
        family="Whisper", size_label=name,
        language="en" if name.endswith(".en") else "multilingual",
        variants=(faster_whisper, mlx), capabilities=_WHISPER)


def _distil(name: str, *, cpu: ModeFit, gpu: ModeFit, mlx_mib: Optional[int],
            prompt: bool = False) -> ModelSpec:
    """``distil-whisper-<name>``: English only on both Whisper engines (forced by the
    ``language`` option, since large-v3's id has no ``.en``); the MLX variant only where
    ``mlx-community`` publishes one (``mlx_mib``). ``prompt`` only where the bench measured it
    helping: medium.en with a prompt loops on long audio (WER 3% to 38% on the CPU, 88% on the
    GPU) and large-v3 gets slightly worse (2% to 5%); small.en gains (65% to 71% of words)."""
    model_id = f"distil-whisper-{name}"
    english = {"language": "en"}
    variants = [ModelVariant(engine="faster_whisper", modes=(Mode.CPU, Mode.GPU),
                             assets=WEIGHTS[f"{model_id}/ct2"], options=english,
                             fit={Mode.CPU: cpu, Mode.GPU: gpu})]
    if mlx_mib is not None:
        variants.append(ModelVariant(engine="mlx_whisper", modes=(Mode.GPU,),
                                     platforms=(_APPLE_GPU,), assets=WEIGHTS[f"{model_id}/mlx"],
                                     options=english, fit={Mode.GPU: ModeFit(mlx_mib)}))
    return ModelSpec(id=model_id, kind=Kind.STT, name=f"Distil-Whisper {name}", licence="MIT",
                     family="Distil-Whisper", size_label=name, language="en",
                     variants=tuple(variants),
                     capabilities=_WHISPER if prompt else ("word_timestamps", "score"))


def _sherpa(model_id: str, model_type: str, mib: int, *, language: str = "",
            hint: str = "") -> ModelVariant:
    """``model_id``'s int8 ONNX variant on sherpa-onnx (a Mac's CPU)."""
    return ModelVariant(engine="sherpa_onnx", modes=(Mode.CPU,), platforms=(_APPLE_CPU,),
                        assets=WEIGHTS[f"{model_id}/onnx"],
                        options={"language": language} if language else {},
                        fit={Mode.CPU: ModeFit(mib, speed_hint=hint)},
                        additional_config={"stt.sherpa_onnx": {"model_type": model_type}})


#: The languages Parakeet TDT 0.6B v3 hears (NVIDIA's model card): 25 European ones.
_EUROPEAN = ("bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it", "lt",
             "lv", "mt", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk")


def _parakeet(version: str, *, gpu_mib: int, cpu_mib: int, english: bool) -> ModelSpec:
    """``parakeet-tdt-0.6b-<version>``: MLX on a Mac's GPU, first; int8 on its CPU. Both stream
    (1.5, D50): cache-aware on MLX, by decoding again on the CPU."""
    model_id = f"parakeet-tdt-0.6b-{version}"
    options = {"language": "en"} if english else {}
    mlx = ModelVariant(engine="parakeet_mlx", modes=(Mode.GPU,), platforms=(_APPLE_GPU,),
                       assets=WEIGHTS[f"{model_id}/mlx"], options=options,
                       fit={Mode.GPU: ModeFit(gpu_mib)})
    return ModelSpec(
        id=model_id, kind=Kind.STT, licence="CC-BY-4.0", family="Parakeet",
        name=f"Parakeet TDT 0.6B {version}" + ("" if english else " · 25 European languages"),
        size_label=f"0.6B {version}", language="en" if english else "multilingual",
        variants=(mlx, _sherpa(model_id, "nemo_transducer", cpu_mib,
                               language="en" if english else "")),
        capabilities=("word_timestamps", "stream"),
        stream_languages=("en",) if english else _EUROPEAN)


def _nemotron() -> ModelSpec:
    """``nemotron-speech-streaming-en-0.6b`` (1.5, D50): NVIDIA's cache-aware streaming
    FastConformer transducer on NeMo, a CUDA GPU on Linux. Its live window is 160 ms chunks
    (``[70, 1]``): D50's bench measured 35 ms a chunk on an A5000 at 0.9 % WER, against 1.8 %
    at 80 ms and 1.2 % at 560 ms. Its need is the worker's peak footprint (load, live and
    whole passes) times 1.15."""
    model_id = "nemotron-speech-streaming-en-0.6b"
    variant = ModelVariant(engine="nemo", modes=(Mode.GPU,), platforms=(_LINUX_CUDA,),
                           assets=WEIGHTS[f"{model_id}/nemo"], options={"language": "en"},
                           fit={Mode.GPU: ModeFit(6200)},
                           additional_config={"stt.nemo": {"stream_context": [70, 1]}})
    return ModelSpec(id=model_id, kind=Kind.STT, name="Nemotron Speech Streaming 0.6B",
                     licence="NVIDIA Open Model License", family="Nemotron Speech",
                     language="en", variants=(variant,),
                     capabilities=("word_timestamps", "stream"), stream_languages=("en",))


def _moonshine(size: str, mib: int) -> ModelSpec:
    model_id = f"moonshine-{size}"
    return ModelSpec(id=model_id, kind=Kind.STT, name=f"Moonshine {size}", licence="MIT",
                     family="Moonshine", size_label=size, language="en",
                     variants=(_sherpa(model_id, "moonshine", mib, language="en"),))


def _tinyasr(languages: str, mib: int) -> ModelSpec:
    """``tinyasr-<languages>``: one of TinyASR's models, named as its file is, for the languages it
    hears. It never guesses which: a request says one of them."""
    model_id = f"tinyasr-{languages}"
    variant = ModelVariant(engine="tinyasr", modes=(Mode.CPU,), platforms=_ANY_CPU,
                           assets=WEIGHTS[f"{model_id}/tzf"], fit={Mode.CPU: ModeFit(mib)})
    return ModelSpec(id=model_id, kind=Kind.STT, licence="Apache-2.0", family="TinyASR",
                     name=f"TinyASR · {languages.replace('-', ', ')}", language="multilingual",
                     variants=(variant,), capabilities=("prompt", "word_timestamps"))


def _phonemes(size: str, mib: int, *, table: Mapping[str, Any], language: str,
              licence: str = "Apache-2.0") -> ModelSpec:
    """``wav2vec2-phonemes-<size>``: a phoneme recogniser on a Mac's CPU, with the CMU
    dictionary beside its weights (the fallback G2P, D46); it scores candidates by their
    phonemes (1.4, D49)."""
    model_id = f"wav2vec2-phonemes-{size}"
    variant = ModelVariant(engine="wav2vec2_onnx", modes=(Mode.CPU,), platforms=(_APPLE_CPU,),
                           assets=WEIGHTS[f"{model_id}/onnx"] + WEIGHTS["cmudict/g2p"],
                           fit={Mode.CPU: ModeFit(mib)},
                           additional_config={"stt.wav2vec2_onnx": dict(table)})
    return ModelSpec(id=model_id, kind=Kind.STT, name="wav2vec2 sound recogniser",
                     licence=licence, family="Sound recogniser", language=language,
                     variants=(variant,), capabilities=("phonemes", "score"))


SPEECH_MODELS: tuple[ModelSpec, ...] = (
    _whisper("tiny", cpu=ModeFit(300), gpu=ModeFit(500), mlx_mib=800),
    _whisper("tiny.en", cpu=ModeFit(300), gpu=ModeFit(500), mlx_mib=800),
    _whisper("base", cpu=ModeFit(400), gpu=ModeFit(700), mlx_mib=1000),
    _whisper("base.en", cpu=ModeFit(400), gpu=ModeFit(700), mlx_mib=1000),
    _whisper("small", cpu=ModeFit(900), gpu=ModeFit(1400), mlx_mib=1900),
    _whisper("small.en", cpu=ModeFit(900), gpu=ModeFit(1400), mlx_mib=1900),
    _whisper("medium", cpu=ModeFit(2000), gpu=ModeFit(2900), mlx_mib=3100),
    _whisper("medium.en", cpu=ModeFit(2000), gpu=ModeFit(2900), mlx_mib=3100),
    _whisper("large-v3", cpu=ModeFit(3800, viable=False), gpu=ModeFit(4700), mlx_mib=3300),
    _whisper("large-v3-turbo", cpu=ModeFit(2000, viable=False), gpu=ModeFit(2500), mlx_mib=2900),
    _parakeet("v2", gpu_mib=3000, cpu_mib=2100, english=True),
    _parakeet("v3", gpu_mib=3000, cpu_mib=2200, english=False),
    _distil("large-v3", cpu=ModeFit(2100, viable=False, speed_hint="too slow on a processor"),
            gpu=ModeFit(2400), mlx_mib=2800),
    _distil("medium.en", cpu=ModeFit(1300), gpu=ModeFit(1700), mlx_mib=2200),
    _distil("small.en", cpu=ModeFit(700), gpu=ModeFit(900), mlx_mib=None, prompt=True),
    _nemotron(),
    _moonshine("tiny", 500),
    _moonshine("base", 700),
    # It takes 200 (the rule above); said to need as much as the smallest Whisper, so that it is
    # never what a machine with little memory starts with.
    _tinyasr("en-es-it-pt", 300),
    _phonemes("large", 1400, language="multilingual", table={
        "inventory": "espeak-ipa", "masks": {"en": list(_ENGLISH_PHONES)},
        "g2p_voices": {"en": "en-us"}}),
)

#: Where a recording is speech (kind ``vad``, 1.7, D52).
