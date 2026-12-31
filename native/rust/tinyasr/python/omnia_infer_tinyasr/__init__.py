"""TinyASR (https://github.com/dkaraush/tinyasr, Apache-2.0), compiled for omnia-infer.

``Recogniser(asr, vad, threads)`` takes a model's files, decompressed; ``languages`` are the ones
it hears; ``transcribe(samples, language, context)`` gives the pieces of a recording (the bytes of
its 16 kHz mono float32 samples), each a list of words ``(text, start, end, joined)``. A file or a
language it cannot take is a ``ValueError``.
"""

from omnia_infer_tinyasr._native import Recogniser

__all__ = ["Recogniser"]
