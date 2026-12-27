"""``PiperSynthesizer``: one piper voice."""

from __future__ import annotations

from typing import Any, ClassVar

from omnia_infer.engines.tts.backends.piper.options import PiperOptions
from omnia_infer.engines.tts.worker.base import Synthesizer
from omnia_infer.engines.worker.assets.espeak import EspeakDataPath
from omnia_infer.engines.worker.server import RequestError


class PiperSynthesizer(Synthesizer):
    Settings: ClassVar[type] = PiperOptions
    _voice: Any = None

    @property
    def loaded(self) -> bool:
        return self._voice is not None

    @property
    def sample_rate(self) -> int:
        return int(getattr(getattr(self._voice, "config", None), "sample_rate", 22050))

    def load(self) -> None:
        named = self.settings.voice or self.model_id.removeprefix("piper-")
        file = self.model_dir / f"{named}.onnx"
        if not file.is_file():
            raise RequestError(f"no piper voice at {file}")
        from piper import PiperVoice
        from piper.phonemize_espeak import ESPEAK_DATA_DIR

        self._voice = PiperVoice.load(str(file),
                                      espeak_data_dir=EspeakDataPath().short(ESPEAK_DATA_DIR))

    def speak(self, text: str, voice: str, *, speed: float) -> bytes:
        """``voice`` says nothing here: a Piper model is one voice. ``speed`` stretches the
        voice's own pace."""
        pace = None
        if speed != 1.0:
            from piper.config import SynthesisConfig

            own = getattr(getattr(self._voice, "config", None), "length_scale", None) or 1.0
            pace = SynthesisConfig(length_scale=own / speed)
        return b"".join(chunk.audio_int16_bytes
                        for chunk in self._voice.synthesize(text, syn_config=pace))
