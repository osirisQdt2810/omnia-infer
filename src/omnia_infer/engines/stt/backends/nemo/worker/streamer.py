"""``NemoCacheAwareStreamer``: a NeMo cache-aware FastConformer, live (1.5, D50).

What NeMo's ``CacheAwareStreamingAudioBuffer`` does for a whole file, done as the audio
arrives: the log-mel features of everything so far are computed again on each feed (a few
milliseconds on the GPU; the last frames wait, since the next audio still changes them), and
every complete chunk of new frames goes through ``conformer_stream_step`` with the encoder's
caches and the previous hypothesis, its pre-encode cache the frames before it. Each chunk costs
the same however long the utterance has run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from omnia_infer.engines.stt.worker.streaming.base import Streamer

if TYPE_CHECKING:
    from omnia_infer.engines.stt.backends.nemo.worker.recogniser import NemoRecogniser

#: Feature frames at the end of the audio not yet read: the next audio still changes them.
_UNSETTLED_FRAMES = 2


class NemoCacheAwareStreamer(Streamer):
    """One utterance on a loaded NeMo model, chunk by chunk with its caches."""

    def __init__(self, recogniser: "NemoRecogniser", context: tuple[int, int] = (70, 1)) -> None:
        super().__init__(recogniser)
        import numpy

        model = recogniser.model
        model.encoder.set_default_att_context_size(list(context))
        model.encoder.setup_streaming_params()
        self._model = model
        self._cfg = model.encoder.streaming_cfg
        self._audio = numpy.zeros(0, dtype=numpy.float32)
        self._frame = 0
        self._step = 0
        self._caches = model.encoder.get_initial_cache_state(batch_size=1)
        self._previous: Optional[Any] = None
        self._text = ""

    def feed(self, samples: Any) -> str:
        import numpy
        import torch

        if len(samples):
            self._audio = numpy.concatenate([self._audio, numpy.asarray(samples, "float32")])
        if not len(self._audio):
            return self._text
        model = self._model
        with torch.inference_mode():
            signal = torch.from_numpy(self._audio).unsqueeze(0).to(model.device)
            length = torch.tensor([signal.shape[1]], device=model.device)
            features, _ = model.preprocessor(input_signal=signal, length=length)
            ready = features.shape[-1] - _UNSETTLED_FRAMES
            while True:
                chunk_size, shift_size, pre_cache = self._sizes()
                if self._frame + chunk_size > ready:
                    break
                self._decode(features, chunk_size, pre_cache)
                self._frame += shift_size
                self._step += 1
        return self._text

    def _sizes(self) -> tuple[int, int, int]:
        """This step's chunk, shift and pre-encode cache, in feature frames (the first step's
        differ where the model says so)."""
        index = 0 if self._step == 0 else 1

        def pick(value: Any) -> int:
            return int(value[index] if isinstance(value, (list, tuple)) else value)

        cfg = self._cfg
        return pick(cfg.chunk_size), pick(cfg.shift_size), pick(cfg.pre_encode_cache_size)

    def _decode(self, features: Any, chunk_size: int, pre_cache: int) -> None:
        import torch

        start = self._frame
        chunk = features[:, :, start:start + chunk_size]
        cache = features[:, :, max(0, start - pre_cache):start]
        if cache.shape[-1] < pre_cache:
            pad = torch.zeros((1, chunk.shape[1], pre_cache - cache.shape[-1]),
                              device=chunk.device, dtype=chunk.dtype)
            cache = torch.cat((pad, cache), dim=-1)
        signal = torch.cat((cache, chunk), dim=-1)
        length = torch.tensor([signal.shape[-1]], device=signal.device)
        channel, time, channel_len = self._caches
        out = self._model.conformer_stream_step(
            processed_signal=signal, processed_signal_length=length,
            cache_last_channel=channel, cache_last_time=time,
            cache_last_channel_len=channel_len, keep_all_outputs=False,
            previous_hypotheses=self._previous, previous_pred_out=None,
            drop_extra_pre_encoded=0 if self._step == 0 else self._cfg.drop_extra_pre_encoded,
            return_transcription=True)
        _pred, texts, channel, time, channel_len, self._previous = out
        self._caches = (channel, time, channel_len)
        best = texts[0] if isinstance(texts, (list, tuple)) and texts else texts
        self._text = str(getattr(best, "text", best) or "").strip()

    def close(self) -> None:
        self._previous = None
        self._caches = (None, None, None)
