"""The gateway's live audio streams, one folder each, over the :class:`~omnia_infer.gateway.live.
base.WorkerStream` they all use.

    activity/    Live speech or silence.
    transcript/  Live words.
"""

from omnia_infer.gateway.live.streams.activity.stream import ActivityStreamSession
from omnia_infer.gateway.live.streams.transcript.stream import TranscriptStreamSession

__all__ = ["ActivityStreamSession", "TranscriptStreamSession"]
