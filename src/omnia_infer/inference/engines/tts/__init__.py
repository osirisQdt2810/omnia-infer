"""Text-to-speech engines: piper, kokoro, viet-tts.

    piper.py     PiperEngine: piper-tts, CPU, one voice per catalog model
    kokoro.py    KokoroEngine: Kokoro-82M, CPU everywhere, CUDA on GPU (Metal: not viable)
    viettts.py   VietTtsEngine (``"viet_tts"``): open Vietnamese TTS, CPU everywhere, CUDA on GPU
"""

from omnia_infer.inference.engines.tts.kokoro import KokoroEngine
from omnia_infer.inference.engines.tts.piper import PiperEngine
from omnia_infer.inference.engines.tts.viettts import VietTtsEngine

__all__ = ["KokoroEngine", "PiperEngine", "VietTtsEngine"]
