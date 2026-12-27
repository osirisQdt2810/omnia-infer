"""A live transcription's decoder, in the speech worker (1.5, D50).

    streamer.py  Streamer (the ABC), CHOICES (``--streaming``)
    redecode/    RedecodeStreamer: the generic one, any recogniser's offline pass again

A native streamer sits beside its recogniser (``recognisers/parakeet/``); the worker's
:class:`~omnia_infer.engines.stt.worker.streaming.sessions.StreamSessions` holds one per open stream.
"""

from omnia_infer.engines.stt.worker.streaming.base import CHOICES, Streamer
from omnia_infer.engines.stt.worker.streaming.redecode.streamer import RedecodeStreamer

__all__ = ["CHOICES", "RedecodeStreamer", "Streamer"]
