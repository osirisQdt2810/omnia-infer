"""The voice-activity worker, run by ``python -m omnia_infer.engines.vad.worker``: live audio in, how
likely each moment of it is speech out (1.7, D52).

    __main__.py   the process entry point: ``app.main()``
    app.py        ActivityApp, main(), parse_args(): the ``POST /v1/audio/activity`` front;
                  ``--detector`` picks the detector
    sessions.py   ActivitySessions, RequestError: the open listens, each with its own state
    resampler.py  Resampler: a listen's audio at the model's rate, chunk by chunk
    detectors/    the VoiceDetector ABC and one subpackage per detector (Silero's)
"""

from omnia_infer.engines.vad.worker.app import ActivityApp, main, parse_args
from omnia_infer.engines.vad.worker.resampler import Resampler
from omnia_infer.engines.vad.worker.sessions import ActivitySessions, RequestError

__all__ = ["ActivityApp", "ActivitySessions", "RequestError", "Resampler", "main", "parse_args"]
