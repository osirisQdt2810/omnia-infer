"""A live transcription's decoder, in the speech worker (1.5, D50).

    redecode/    RedecodeStreamer: the generic one, any recogniser's offline pass again
    base.py      What a live decoder must do.
    sessions.py  The live transcriptions that are open now.

A native streamer sits beside its recogniser (``backends/parakeet_mlx/worker/``); the worker's
:class:`~omnia_infer.engines.stt.worker.streaming.sessions.StreamSessions` holds one per open
stream.
"""

from omnia_infer.engines.stt.worker.streaming.base import CHOICES, Streamer
from omnia_infer.engines.stt.worker.streaming.redecode.streamer import RedecodeStreamer

__all__ = ["CHOICES", "RedecodeStreamer", "Streamer"]
