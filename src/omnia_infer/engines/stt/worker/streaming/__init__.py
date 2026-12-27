"""A live transcription, in the recogniser's process (1.5, D50).

    sessions.py  StreamSessions: the ones that are open, and which decoder each gets
    base.py      Streamer: one utterance decoded as it arrives
    redecode/    RedecodeStreamer: the generic one, any recogniser's whole pass again

An engine's own decoder lies beside its recogniser (``backends/parakeet_mlx/worker/streamer.py``).
"""
