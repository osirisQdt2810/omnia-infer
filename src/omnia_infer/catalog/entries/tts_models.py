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
from omnia_infer.devices.machine import PlatformPattern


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


#: dangvansam/viet-tts, pinned at its current HEAD commit (§7: read from the HF API, not
#: invented): the six files ``viettts.tts.TTS`` requires (its own ``required_files`` list).
_VIET_TTS_REVISION = "4a855522ff4bd8d3ee2c356c2fc62ef691e2102e"
_VIET_TTS_FILES: tuple[tuple[str, int, str], ...] = (
    ("config.yaml", 4200, "6e29bf4627dd5e5a426f2132a31f99cdb7c55fbc38355d071b31cd708e7cb69e"),
    ("flow.pt", 419901370, "1411de192039a21d53f0bf1968feb50586ce71d81ea1443f8163f4d1c46c5455"),
    ("hift.pt", 81896716, "91e679b6ca1eff71187ffb4f3ab0444935594cdcc20a9bd12afad111ef8d6012"),
    ("llm.pt", 1260740644, "c1773e5afe16a88ee82e33cf510a07717ce1346d2e74856733d72dc297a9a017"),
    ("speech_embedding.onnx", 28303423,
    "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73"),
    ("speech_tokenizer.onnx", 522625011,
    "56285ddd4a83e883ee0cb9f8d69c1089b53a94b1f78ff7e4a0224a27eb4cb486"),
)


def _viet_tts() -> ModelSpec:
    """viet-tts' own weights, pinned from its model card (``dangvansam/viet-tts``) the same way
    every other HF-hosted engine here is (§7): ``VietTtsEngine.launch()`` already points
    ``viettts.tts.TTS`` at this kind-named cache folder, so pinning these assets is all pick time
    needed to stop the worker's own ``download_model()`` fallback from ever running."""
    return ModelSpec(
        id="viet-tts", kind=Kind.TTS, name="VietTTS", licence="Apache-2.0", language="vi",
        voices=(VoiceSpec("nu-nhe-nhang", name="Nu Nhe Nhang", language="vi", gender="Female"),
               VoiceSpec("cdteam", name="CDTeam", language="vi", gender="Male")),
        variants=(ModelVariant(
            engine="viet_tts", modes=(Mode.CPU, Mode.GPU),
            platforms=(PlatformPattern.ANY,),
            assets=tuple(PinnedAsset.huggingface("dangvansam/viet-tts", _VIET_TTS_REVISION,
                                                path, size, sha256)
                        for path, size, sha256 in _VIET_TTS_FILES),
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
