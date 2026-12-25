"""The gateway's own speech services: what serves speech beside the models.

    sound_alikes.py       SoundAlikeTable: the English words that sound like a word (1.3), from
                          the table in ``data/`` (CMUdict and wordfreq, CC BY-SA 4.0:
                          ``data/NOTICE.md``)
    worker_stream.py      WorkerStream, StreamFailure: one live recording's calls to a model's
                          worker, between the client's WebSocket and it
    streams/              the streams: TranscriptStreamSession (1.5), ActivityStreamSession (1.7)
"""

from omnia_infer.server.services.speech.sound_alikes import SoundAlikeTable
from omnia_infer.server.services.speech.streams import (
    ActivityStreamSession,
    TranscriptStreamSession,
)
from omnia_infer.server.services.speech.worker_stream import StreamFailure, WorkerStream

__all__ = ["ActivityStreamSession", "SoundAlikeTable", "StreamFailure",
           "TranscriptStreamSession", "WorkerStream"]
