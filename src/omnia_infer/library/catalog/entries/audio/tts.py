"""TTS: piper voices, kokoro-82m, VieNeu-TTS, viet-tts. Pins moved from Omnia's
``core/providers/tts/local/voice_models.py`` (piper) and ``kokoro_server.py`` (kokoro); their
files are the manifest's ``[[weights]]`` rows (``WEIGHTS``, D39), which also generate the Kokoro
worker's own pin tables (``engines/tts/backends/kokoro/worker/pins.py``).
"""

from __future__ import annotations

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.library.catalog.entries.weights import WEIGHTS
from omnia_infer.library.catalog.models import ModeFit, ModelSpec, ModelVariant, VoiceSpec


def _piper_voice(voice: str, *, language: str, name: str, gender: str) -> ModelSpec:
    """One Piper voice = one catalog model (§2.5): ``<lang_code>-<name>-<quality>``, its
    ``.onnx`` and ``.onnx.json`` the ``piper-<voice>/onnx`` weights row."""
    _lang_code, voice_name, _quality = voice.split("-")
    assets = WEIGHTS[f"piper-{voice}/onnx"]
    return ModelSpec(
        id=f"piper-{voice}", kind=Kind.TTS, name=f"Piper · {language} · {voice_name}",
        licence="MIT", language=language, family="Piper", size_label=voice_name,
        voices=(VoiceSpec("default", name=name, language=language, gender=gender),),
        variants=(ModelVariant(engine="piper", modes=(Mode.CPU,), assets=assets,
                              fit={Mode.CPU: ModeFit(round(sum(a.size for a in assets)
                                                          / 1_000_000))}),),
    )


def _kokoro() -> ModelSpec:
    voice_assets = tuple(sorted(WEIGHTS["kokoro-82m/voices"], key=lambda a: a.path))
    # ``voices/<voice>.pt``: one voice a file.
    voices = tuple(VoiceSpec(name, name=name)
                   for name in (a.path[len("voices/"):-len(".pt")] for a in voice_assets))
    assets = WEIGHTS["kokoro-82m/model"] + voice_assets
    return ModelSpec(
        id="kokoro-82m", kind=Kind.TTS, name="Kokoro 82M · 54 English voices",
        licence="Apache-2.0", language="en", voices=voices, family="Kokoro",
        variants=(ModelVariant(
            engine="kokoro", modes=(Mode.CPU, Mode.GPU), assets=assets,
            fit={Mode.CPU: ModeFit(round(sum(a.size for a in assets) / 1_000_000)),
                Mode.GPU: ModeFit(round(sum(a.size for a in assets) / 1_000_000))}),),
    )


def _viet_tts() -> ModelSpec:
    """viet-tts' own weights, pinned from its model card (``dangvansam/viet-tts``) the same way
    every other HF-hosted engine here is (§7): ``VietTtsEngine.launch()`` already points
    ``viettts.tts.TTS`` at this kind-named cache folder, so pinning these assets is all pick time
    needed to stop the worker's own ``download_model()`` fallback from ever running."""
    return ModelSpec(
        id="viet-tts", kind=Kind.TTS, name="VietTTS", licence="Apache-2.0", language="vi",
        family="VietTTS",
        voices=(VoiceSpec("nu-nhe-nhang", name="Nu Nhe Nhang", language="vi", gender="Female"),
               VoiceSpec("cdteam", name="CDTeam", language="vi", gender="Male")),
        variants=(ModelVariant(
            engine="viet_tts", modes=(Mode.CPU, Mode.GPU),
            platforms=(PlatformPattern.ANY,),
            assets=WEIGHTS["viet-tts/pt"],
            fit={Mode.CPU: ModeFit(2000), Mode.GPU: ModeFit(2800)}),),
    )


#: VieNeu-TTS' preset voices: ``(id, name, where it is from, gender)``; the id is the name in ASCII.
_VIENEU_VOICES = (
    ("pham-tuyen", "Phạm Tuyên", "North", "Male"), ("quynh-anh", "Quỳnh Anh", "North", "Female"),
    ("minh-duc", "Minh Đức", "North", "Male"), ("doan-trang", "Đoan Trang", "North", "Female"),
    ("truc-ly", "Trúc Ly", "North", "Female"), ("mai-anh", "Mai Anh", "North", "Female"),
    ("ngoc-huyen", "Ngọc Huyền", "North", "Female"), ("hai-dang", "Hải Đăng", "North", "Male"),
    ("adam-bua", "Adam bựa", "North", "Male"), ("ngoc-linh", "Ngọc Linh", "North", "Female"),
    ("quoc-tuan", "Quốc Tuấn", "North", "Male"), ("thanh-binh", "Thanh Bình", "North", "Male"),
    ("thien-minh", "Thiện Minh", "North", "Male"),
    ("thien-tam-duc", "Thiền Tâm Đức", "North", "Male"),
    ("xuan-vinh", "Xuân Vĩnh", "North", "Male"),
    ("ngoc-tran", "Ngọc Trân", "Central", "Female"),
    ("quang-son", "Quang Sơn", "Central", "Male"),
    ("adam", "Adam", "South", "Male"), ("duc-tri", "Đức Trí", "South", "Male"),
    ("kim-thanh", "Kim Thanh", "South", "Female"), ("minh-triet", "Minh Triết", "South", "Male"),
    ("my-duyen", "Mỹ Duyên", "South", "Female"), ("thai-son", "Thái Sơn", "South", "Male"),
    ("thuc-doan", "Thục Đoan", "South", "Female"), ("thuy-dung", "Thùy Dung", "South", "Female"),
)


def _vieneu() -> ModelSpec:
    """VieNeu-TTS v3 Turbo. Its card, at the pinned revision, puts the weights and the preset voices
    under Apache-2.0 and says that the people behind the voices agreed to it; the codec it decodes
    with and its phonemizer have the same licence. Its package marks the sound it makes only where
    ``resemble-perth`` is installed, which this engine's locks leave out."""
    assets = WEIGHTS["vieneu-tts-v3-turbo/onnx"] + WEIGHTS["vieneu-tts-v3-turbo/codec"]
    return ModelSpec(
        id="vieneu-tts-v3-turbo", kind=Kind.TTS,
        name=f"VieNeu-TTS v3 Turbo · {len(_VIENEU_VOICES)} Vietnamese voices",
        licence="Apache-2.0", language="vi", family="VieNeu-TTS",
        voices=tuple(VoiceSpec(voice, name=f"{name} ({region})", language="vi", gender=gender)
                     for voice, name, region, gender in _VIENEU_VOICES),
        variants=(ModelVariant(engine="vieneu", modes=(Mode.CPU,), assets=assets,
                               fit={Mode.CPU: ModeFit(1500)}),),
    )


TTS_MODELS: tuple[ModelSpec, ...] = (
    _piper_voice("vi_VN-vais1000-medium", language="vi", name="vais1000", gender="Female"),
    _kokoro(),
    _vieneu(),
    _viet_tts(),
)
