"""A live transcription's decoder, in the speech worker (1.5, D50).

    streamer.py  Streamer (the ABC), CHOICES (``--streaming``)
    redecode/    RedecodeStreamer: the generic one, any recogniser's offline pass again

A native streamer sits beside its recogniser (``recognisers/parakeet/``); the worker's
:class:`~omnia_infer.engines.stt.worker.stream_sessions.StreamSessions` holds one per open stream.
"""

from omnia_infer.engines.stt.worker.streaming.redecode.streamer import RedecodeStreamer
from omnia_infer.engines.stt.worker.streaming.streamer import CHOICES, Streamer

__all__ = ["CHOICES", "RedecodeStreamer", "Streamer"]
