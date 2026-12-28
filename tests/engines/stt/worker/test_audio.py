"""``PcmDecoder`` on a real 16 kHz clip, where PyAV and numpy are installed."""

from __future__ import annotations

import io
import struct
import wave

import pytest

from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE, PcmDecoder


class TestPcmDecoder:
    @staticmethod
    def _wav(samples: list[int], rate: int = SAMPLE_RATE) -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as clip:
            clip.setnchannels(1)
            clip.setsampwidth(2)
            clip.setframerate(rate)
            clip.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        return buffer.getvalue()

    def test_a_16_khz_clip_decodes_to_float_samples(self):
        pytest.importorskip("av")
        numpy = pytest.importorskip("numpy")
        samples = [0, 16384, -16384, 32767] * 4000

        decoded = PcmDecoder.decode(self._wav(samples))

        assert decoded.dtype == numpy.float32
        assert len(decoded) == len(samples)
        assert decoded[:4].tolist() == pytest.approx([0.0, 0.5, -0.5, 32767 / 32768])

    def test_silence_is_a_second_of_nothing(self):
        pytest.importorskip("numpy")
        assert not PcmDecoder.silence().any()
        assert (len(PcmDecoder.silence()), PcmDecoder.silence().dtype) == (SAMPLE_RATE, "float32")
