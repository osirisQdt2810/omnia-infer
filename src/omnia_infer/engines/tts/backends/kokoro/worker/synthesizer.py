"""``KokoroSynthesizer``: one Kokoro model and its voices, loaded with the first request that is
spoken."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, ClassVar, Optional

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
from omnia_infer.engines.worker.assets.pinned_files import PinnedFiles


class KokoroSynthesizer(Synthesizer):
    Settings: ClassVar[type] = KokoroOptions
    voices = tuple(sorted(VOICE_FILES))
    sample_rate = 24000

    def __init__(self, model_id: str, model_dir: Path, settings: Any = None) -> None:
        super().__init__(model_id, model_dir, settings)
        self._model: Optional[Any] = None
        #: An accent's code -> what turns text into its sounds.
        self._pipelines: dict[str, Any] = {}
        self._lock = threading.Lock()

    def load(self) -> None:
        """Verify the pinned model files are present (the gateway fetched them already)."""
        PinnedFiles(self.model_dir).verify(MODEL_FILES)

    def speak(self, text: str, voice: str, *, speed: float) -> bytes:
        folder = self.model_dir / "voices"
        PinnedFiles(folder).verify({f"{voice}.pt": VOICE_FILES[voice]})
        with self._lock:
            model = self._loaded_model()
            pipeline = self._pipeline(self.settings.lang_code or voice[:1])
            spoken = pipeline(text, voice=str(folder / f"{voice}.pt"), speed=speed, model=model)
            return self.pcm16([result.audio.detach().cpu().numpy() for result in spoken
                               if result.audio is not None])

    def _pipeline(self, accent: str) -> Any:
        from kokoro import KPipeline

        if accent not in self._pipelines:
            self.shorten_espeak_data()
            self._pipelines[accent] = KPipeline(lang_code=accent, repo_id=REPO_ID, model=False)
        return self._pipelines[accent]

    def _loaded_model(self) -> Any:
        """On CUDA where this environment's torch has it, else on the processor (Apple's GPU
        measured slower than that)."""
        import torch
        from kokoro import KModel

        if self._model is None:
            # The same generated names load() verified (one manifest row, D39).
            model = KModel(repo_id=REPO_ID, config=str(self.model_dir / CONFIG_FILE),
                           model=str(self.model_dir / CHECKPOINT_FILE))
            self._model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        return self._model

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
