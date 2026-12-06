"""TTS: piper voices, kokoro-82m, viet-tts. Pins moved byte for byte from Omnia's
``core/providers/tts/local/voice_models.py`` (piper) and ``kokoro_server.py`` (kokoro, re-used
directly from the ported worker so the pins exist in exactly one place, §2.5).
"""

from __future__ import annotations

from omnia_infer_client.schemas.common import Kind, Mode

from omnia_infer.catalog.model_spec import ModelSpec
from omnia_infer.catalog.model_variant import ModeFit, ModelVariant
from omnia_infer.catalog.pinned_asset import PinnedAsset
from omnia_infer.catalog.voice_spec import VoiceSpec
from omnia_infer.environment import PlatformPattern


def _piper_voice(voice: str, *, weights_sha256: str, weights_size: int, config_sha256: str,
                 config_size: int, language: str, name: str, gender: str) -> ModelSpec:
    """One Piper voice = one catalog model (§2.5): ``<family>/<lang_code>/<name>/<quality>``."""
    lang_code, voice_name, quality = voice.split("-")
    family = lang_code.split("_")[0]
    base = (f"https://huggingface.co/rhasspy/piper-voices/resolve/main/{family}/{lang_code}/"
           f"{voice_name}/{quality}/{voice}")
    assets = (
        PinnedAsset(f"{base}.onnx?download=true", weights_size, weights_sha256, f"{voice}.onnx"),
        PinnedAsset(f"{base}.onnx.json?download=true", config_size, config_sha256,
                   f"{voice}.onnx.json"),
    )
    return ModelSpec(
        id=f"piper-{voice}", kind=Kind.TTS, name=f"Piper · {language} · {voice_name}",
        licence="MIT", language=language,
        voices=(VoiceSpec("default", name=name, language=language, gender=gender),),
        variants=(ModelVariant(engine="piper", modes=(Mode.CPU,), assets=assets,
                              fit={Mode.CPU: ModeFit(round(sum(a.size for a in assets)
                                                          / 1_000_000))}),),
    )


def _kokoro() -> ModelSpec:
    from omnia_infer.workers.tts.kokoro_worker import MODEL_FILES, REVISION, VOICE_FILES

    repo = "hexgrad/Kokoro-82M"
    model_assets = tuple(PinnedAsset.huggingface(repo, REVISION, path, size, sha256)
                        for path, (size, sha256) in MODEL_FILES.items())
    voices = tuple(VoiceSpec(name, name=name) for name in sorted(VOICE_FILES))
    voice_assets = tuple(PinnedAsset.huggingface(repo, REVISION, f"voices/{name}.pt", size,
                                                sha256)
                        for name, (size, sha256) in sorted(VOICE_FILES.items()))
    assets = model_assets + voice_assets
    return ModelSpec(
        id="kokoro-82m", kind=Kind.TTS, name="Kokoro 82M · 54 English voices",
        licence="Apache-2.0", language="en", voices=voices,
        variants=(ModelVariant(
            engine="kokoro", modes=(Mode.CPU, Mode.GPU), assets=assets,
            fit={Mode.CPU: ModeFit(round(sum(a.size for a in assets) / 1_000_000)),
                Mode.GPU: ModeFit(round(sum(a.size for a in assets) / 1_000_000))}),),
    )


def _viet_tts() -> ModelSpec:
    """No pinned source exists in this repository for viet-tts' own weights (it ships its model
    pack through its own installer, not a byte-for-byte HF pin, §7): no PinnedAsset here, same
    treatment as the vLLM/diffusers HF-repo variants."""
    return ModelSpec(
        id="viet-tts", kind=Kind.TTS, name="VietTTS", licence="Apache-2.0", language="vi",
        voices=(VoiceSpec("nu-nhe-nhang", name="Nu Nhe Nhang", language="vi", gender="Female"),
               VoiceSpec("cdteam", name="CDTeam", language="vi", gender="Male")),
        variants=(ModelVariant(
            engine="viet_tts", modes=(Mode.CPU, Mode.GPU),
            platforms=(PlatformPattern.ANY,),
            fit={Mode.CPU: ModeFit(2000), Mode.GPU: ModeFit(2800)}),),
    )


TTS_MODELS: tuple[ModelSpec, ...] = (
    _piper_voice(
        "vi_VN-vais1000-medium",
        weights_sha256="ec7c89e2c85f4d1edc24b6120c18aaf1bda614f06b511567eb9c7c0de15e2dab",
        weights_size=63201294,
        config_sha256="fafb9da1354ed4b77c31af228ed41fb41cd825c14cffa105454b25e6ae751ee0",
        config_size=4860, language="vi", name="vais1000", gender="Female",
    ),
    _kokoro(),
    _viet_tts(),
)
