"""The gateway's live audio streams, one module per stream over the :class:`~omnia_infer.server.
services.speech.worker_stream.WorkerStream` they share.

    transcript.py  TranscriptStreamSession: one live transcription (1.5, D50)
    activity.py    ActivityStreamSession: where a live recording is speech (1.7, D52)
"""

from omnia_infer.gateway.live.streams.activity.stream import ActivityStreamSession
from omnia_infer.gateway.live.streams.transcript.stream import TranscriptStreamSession

__all__ = ["ActivityStreamSession", "TranscriptStreamSession"]
