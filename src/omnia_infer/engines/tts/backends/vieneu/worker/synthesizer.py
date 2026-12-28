"""``VieneuSynthesizer``: VieNeu-TTS v3 Turbo and its preset voices, on ONNX Runtime.

The package's own entry (``vieneu.Vieneu``) fetches its model, and takes a voice from any recording
it is given. Used here is the layer below it, on the model's pinned folder: the engine, and the
package's rules for cutting a text and saying it. A voice is one of the presets the package brings,
and nothing else. vieneu and numpy are imported inside the methods only: they exist in this engine's
env."""

from __future__ import annotations

import json
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any, ClassVar, Optional

from omnia_infer.engines.tts.backends.vieneu.options import VieneuOptions
from omnia_infer.engines.tts.backends.vieneu.worker.pace import Pace
from omnia_infer.engines.tts.worker.base import Synthesizer

#: How freely the model draws its sounds: as its makers advise, and for a word or two, where it has
#: little to go by. Of two syllables Whisper understood 72 in 100 at 0.8, and 83 at 0.3 (of one 46,
#: and 52; 40 words and 20 pairs, four voices, several draws).
FREELY, CAREFULLY, SHORT = 0.8, 0.3, 3


class VieneuSynthesizer(Synthesizer):
    Settings: ClassVar[type] = VieneuOptions
    sample_rate = 48000

    def __init__(self, model_id: str, model_dir: Path, settings: Any = None) -> None:
        super().__init__(model_id, model_dir, settings)
        self._engine: Optional[Any] = None
        #: A voice's name -> who speaks, and a few words of theirs, as the model reads them.
        self._speakers: dict[str, tuple[Any, Any]] = {}
        self._lock = threading.Lock()

    def load(self) -> None:
        import numpy as np
        import vieneu
        from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine
        from vieneu_utils.core_utils import strip_encoder_pad_frame

        presets = Path(vieneu.__file__).parent / "assets" / "voices_v3_turbo.json"
        for name, voice in json.loads(presets.read_text("utf-8"))["presets"].items():
            self._speakers[name] = (np.asarray(voice["speaker_emb"], np.float32),
                                    strip_encoder_pad_frame(np.asarray(voice["codes"], np.int64)))
        self.voices = tuple(self._speakers)
        self._engine = OnnxV3LiteEngine(
            checkpoint_path=str(self.model_dir),
            onnx_dir=str(self.file("onnx_update/config.json").parent),
            codec_dir=str(self.file("codec/codec_browser_onnx_meta.json").parent))
        self.speak("xin chào", self.voice_for(""), speed=1.0)  # its dictionary is read with a text

    def voice_for(self, asked: str) -> str:
        """By a voice's own name (``Phạm Tuyên``) or that name in ASCII (``pham-tuyen``)."""
        wanted = self.plain(asked or self.settings.voice)
        return next((name for name in self.voices if self.plain(name) == wanted),
                    None) or super().voice_for(asked)

    @staticmethod
    def plain(name: str) -> str:
        """``name`` in ASCII: small letters without their marks, ``-`` between the words."""
        letters = unicodedata.normalize("NFD", str(name).lower().replace("đ", "d"))
        return "-".join(re.findall("[a-z0-9]+", letters.encode("ascii", "ignore").decode()))

    def speak(self, text: str, voice: str, *, speed: float) -> bytes:
        from vieneu_utils.core_utils import gaps_to_silence, join_audio_chunks, syllable_count
        from vieneu_utils.phonemize_text import (
            normalize_to_chunks_v3_with_gaps,
            phonemize_text_with_emotions,
        )

        speaker, words = self._speakers[voice]
        pieces, pauses = normalize_to_chunks_v3_with_gaps(text)
        said = []
        with self._lock:
            for sounds in map(phonemize_text_with_emotions, pieces):
                said.append(self._engine.infer(
                    sounds, speaker_emb=speaker, ref_codes=words,
                    temperature=CAREFULLY if syllable_count(sounds) <= SHORT else FREELY))
        sound = join_audio_chunks(said, self.sample_rate, silence_ps=gaps_to_silence(pauses))
        return self.pcm16([Pace.of(sound, self.sample_rate, speed)] if len(sound) else [])
