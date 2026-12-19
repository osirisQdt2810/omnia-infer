"""The gateway's own speech services: what serves a transcription beside the models.

    sound_alikes.py       SoundAlikeTable: the English words that sound like a word (1.3), from
                          the table in ``data/`` (CMUdict and wordfreq, CC BY-SA 4.0:
                          ``data/NOTICE.md``)
    transcript_stream.py  TranscriptStreamSession, StreamFailure: one live transcription,
                          between the client's WebSocket and the model's worker (1.5, D50)
"""

from omnia_infer.server.services.speech.sound_alikes import SoundAlikeTable
from omnia_infer.server.services.speech.transcript_stream import (
    StreamFailure,
    TranscriptStreamSession,
)

__all__ = ["SoundAlikeTable", "StreamFailure", "TranscriptStreamSession"]
