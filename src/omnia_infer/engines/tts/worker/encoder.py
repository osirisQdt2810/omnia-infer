"""``AudioEncoder``: 16-bit PCM samples to ``wav``/``mp3``/``opus``/``flac`` bytes.

``wav`` needs only the stdlib (``wave``); the compressed formats need ``av`` (PyAV), which an
engine's lock may or may not install: one that only ever answers ``wav`` need not depend on it.
It turns one synthesis's raw samples into one audio file, and joins or cuts nothing (D1).

Holds: ``UnsupportedFormat``, ``AudioEncoder``.
"""

from __future__ import annotations

import io
import tempfile
import wave
from pathlib import Path


class UnsupportedFormat(ValueError):
    """``format`` is not one this encoder (or this engine's env) can produce."""


class AudioEncoder:
    def __init__(self, sample_rate: int, channels: int = 1) -> None:
        self.sample_rate = sample_rate
        self.channels = channels

    def check(self, response_format: str) -> None:
        """Whether ``response_format`` can be made here; asked before a text is spoken for nothing.

        Raises:
            UnsupportedFormat: a format nobody makes, or one this engine's env lacks ``av`` for.
        """
        if response_format in ("wav", "pcm"):
            return
        if response_format not in ("mp3", "opus", "flac", "aac"):
            raise UnsupportedFormat(f"unsupported response_format {response_format!r}")
        try:
            import av  # noqa: F401 - only to raise a clear message when it is not installed
        except ImportError as exc:
            raise UnsupportedFormat(
                f"{response_format!r} needs the av package, which this engine does not "
                "install; ask for 'wav' instead") from exc

    def encode(self, pcm: bytes, response_format: str) -> bytes:
        self.check(response_format)
        if response_format in ("wav", "pcm"):
            return pcm if response_format == "pcm" else self._wav(pcm)
        return self._transcoded(pcm, response_format)

    def _wav(self, pcm: bytes) -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as writer:
            writer.setnchannels(self.channels)
            writer.setsampwidth(2)
            writer.setframerate(self.sample_rate)
            writer.writeframes(pcm)
        return buffer.getvalue()

    def _transcoded(self, pcm: bytes, response_format: str) -> bytes:
        import av

        codec = {"mp3": "libmp3lame", "opus": "libopus", "flac": "flac", "aac": "aac"}[
            response_format]
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / f"speech.{response_format}"
            output = av.open(str(target), mode="w")
            try:
                stream = output.add_stream(codec, rate=self.sample_rate)
                frame = av.AudioFrame(format="s16", layout="mono" if self.channels == 1 else
                                      "stereo", samples=len(pcm) // (2 * self.channels))
                frame.planes[0].update(pcm)
                frame.sample_rate = self.sample_rate
                for packet in stream.encode(frame):
                    output.mux(packet)
                for packet in stream.encode(None):
                    output.mux(packet)
            finally:
                output.close()
            return target.read_bytes()
