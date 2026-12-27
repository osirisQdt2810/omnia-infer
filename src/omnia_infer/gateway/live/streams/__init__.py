"""The gateway's live audio streams, one module per stream over the :class:`~omnia_infer.server.
services.speech.worker_stream.WorkerStream` they share.

    activity/    Live speech or silence.
    transcript/  Live words.
"""

from omnia_infer.gateway.live.streams.activity.stream import ActivityStreamSession
from omnia_infer.gateway.live.streams.transcript.stream import TranscriptStreamSession

__all__ = ["ActivityStreamSession", "TranscriptStreamSession"]
