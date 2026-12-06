"""Text-to-speech engines: piper, kokoro, viet-tts.

    base.py       TextToSpeechEngine: the kind base (speech path, voices, formats)
    piper.py      PiperEngine: piper-tts, CPU, one voice per catalog model
    kokoro.py     KokoroEngine: Kokoro-82M, CPU everywhere, CUDA on GPU (Metal: not viable)
    viet_tts.py   VietTtsEngine: open Vietnamese TTS, CPU everywhere, CUDA on GPU
"""

from omnia_infer.engines.tts import kokoro, piper, viet_tts  # noqa: F401 - registers the engines
from omnia_infer.engines.tts.base import TextToSpeechEngine

__all__ = ["TextToSpeechEngine"]
