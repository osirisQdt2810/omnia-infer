"""``KokoroSynthesizer``: one Kokoro model and its voices."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, ClassVar

from omnia_infer.engines.tts.backends.kokoro.options import KokoroOptions
from omnia_infer.engines.tts.backends.kokoro.worker.pins import (
    CHECKPOINT_FILE,
    CONFIG_FILE,
    MODEL_FILES,
    REPO_ID,
    VOICE_FILES,
)
from omnia_infer.engines.tts.worker.base import Synthesizer
from omnia_infer.engines.worker.assets.espeak import EspeakDataPath
from omnia_infer.engines.worker.server import RequestError


def resolve_device(requested: str, *, cuda: bool, mps: bool) -> str:
    """``auto`` is CUDA when there is one, else the CPU (MPS measured slower, Omnia's own
    measurement: skipped unless explicitly asked for — needs reconfirming on current torch/MPS,
    §7)."""
    available = {"cpu": True, "cuda": cuda, "mps": mps}
    if requested in available:
        return requested if available[requested] else "cpu"
    return "cuda" if cuda else "cpu"


class KokoroSynthesizer(Synthesizer):
    """One Kokoro model, loaded once; ``speak`` returns raw 16-bit PCM samples."""

    Settings: ClassVar[type] = KokoroOptions
    voices = tuple(sorted(VOICE_FILES))

    def __init__(self, model_id: str, model_dir: Path, settings: Any = None) -> None:
        super().__init__(model_id, model_dir, settings)
        self._models: dict[str, Any] = {}       # device -> KModel
        self._pipelines: dict[str, Any] = {}     # lang_code -> KPipeline (no model)
        self._lock = threading.Lock()
        self._ready = False

    @property
    def sample_rate(self) -> int:
        return 24000

    @property
    def loaded(self) -> bool:
        return self._ready

    def load(self) -> None:
        """Verify the pinned model files are present (the gateway fetched them already)."""
        from omnia_infer.engines.worker.assets.pinned_files import PinnedFiles

        PinnedFiles(self.model_dir).verify(MODEL_FILES)
        self._ready = True

    def speak(self, text: str, voice: str, *, speed: float) -> bytes:
        voice = voice or self.settings.voice
        if voice not in VOICE_FILES:
            raise RequestError(f"unknown Kokoro voice {voice!r}")
        from omnia_infer.engines.worker.assets.pinned_files import PinnedFiles

        voice_path = self.model_dir / "voices" / f"{voice}.pt"
        PinnedFiles(self.model_dir / "voices").verify({f"{voice}.pt": VOICE_FILES[voice]})
        with self._lock:
            pcm = self._infer(text, str(voice_path),
                              self.settings.lang_code or voice[:1], speed, "auto")
        if not pcm:
            raise RequestError("nothing to speak in this text")
        return pcm

    def _infer(self, text: str, voice_path: str, lang_code: str, speed: float,
              device: str) -> bytes:
        import numpy as np
        import torch
        from kokoro import KModel, KPipeline

        self.shorten_espeak_data()

        resolved = resolve_device(device, cuda=torch.cuda.is_available(),
                                  mps=torch.backends.mps.is_available())
        model = self._models.get(resolved)
        if model is None:
            # The same generated names load() verified (one manifest row, D39).
            model = KModel(repo_id=REPO_ID, config=str(self.model_dir / CONFIG_FILE),
                           model=str(self.model_dir / CHECKPOINT_FILE))
            model = self._models[resolved] = model.to(resolved).eval()
        pipeline = self._pipelines.get(lang_code)
        if pipeline is None:
            pipeline = KPipeline(lang_code=lang_code, repo_id=REPO_ID, model=False)
            self._pipelines[lang_code] = pipeline
        chunks = [result.audio.detach().cpu().numpy() for result in
                 pipeline(text, voice=voice_path, speed=speed, model=model)
                 if result.audio is not None]
        if not chunks:
            return b""
        audio = np.clip(np.concatenate(chunks), -1.0, 1.0)
        return bytes((audio * 32767.0).astype("<i2").tobytes())

    @staticmethod
    def shorten_espeak_data() -> None:
        """misaki points phonemizer at ``espeakng_loader``'s data folder, deep in the env's
        site-packages, when it is imported: point it at a short path instead (before the first
        pipeline phonemizes anything)."""
        import espeakng_loader
        import misaki.espeak  # noqa: F401 - sets the long path, overridden below
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_data_path(
            str(EspeakDataPath().short(Path(espeakng_loader.get_data_path()))))
