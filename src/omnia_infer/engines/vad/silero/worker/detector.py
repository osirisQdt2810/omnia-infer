"""``SileroDetector``: Silero VAD (MIT) on ONNX Runtime, one CPU thread.

The model reads 32 ms of 16 kHz audio with the last 4 ms before it, and carries a recurrent
state from window to window: both belong to the listen (:class:`SileroState`); the session is
shared, and ONNX Runtime runs it from several threads. A window takes about a tenth of a
millisecond, so one thread serves every listen (``intra_op_num_threads`` 1: a pool's hand-over
costs more than the work).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

from omnia_infer.engines.vad.worker.detector import DetectorState, VoiceDetector

#: The weights' file, as the catalog names it.
MODEL_FILE = "silero_vad.onnx"
#: The samples before a window the model reads with it.
CONTEXT_SAMPLES = 64
#: The recurrent state's shape.
_STATE_SHAPE = (2, 1, 128)


class SileroDetector(VoiceDetector):
    """Silero VAD (see the module docstring)."""

    name: ClassVar[str] = "silero"
    sample_rate: ClassVar[int] = 16000
    window_samples: ClassVar[int] = 512

    def __init__(self, model_id: str, model_dir: Path, options: Any = None) -> None:
        super().__init__(model_id, model_dir, options)
        self._session: Any = None

    @property
    def loaded(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        import numpy
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = onnxruntime.InferenceSession(str(self.model_dir / MODEL_FILE), options,
                                               providers=["CPUExecutionProvider"])
        # The first run plans the graph's memory: pay for it here, not on a word's first window.
        SileroState(session).probability(numpy.zeros(self.window_samples, numpy.float32))
        self._session = session

    def listen(self) -> "SileroState":
        return SileroState(self._session)


class SileroState(DetectorState):
    """One listen: the model's recurrent state and the end of the last window."""

    def __init__(self, session: Any) -> None:
        import numpy

        self._session = session
        self._state = numpy.zeros(_STATE_SHAPE, numpy.float32)
        self._context = numpy.zeros(CONTEXT_SAMPLES, numpy.float32)
        self._rate = numpy.array(SileroDetector.sample_rate, numpy.int64)

    def probability(self, window: Any) -> float:
        import numpy

        heard = numpy.concatenate([self._context, window])[numpy.newaxis]
        output, self._state = self._session.run(
            None, {"input": heard, "state": self._state, "sr": self._rate})
        self._context = window[-CONTEXT_SAMPLES:]
        return float(output[0][0])
