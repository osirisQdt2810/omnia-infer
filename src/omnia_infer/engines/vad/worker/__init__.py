"""What every voice-activity engine runs.

    api.py      VoiceActivityApi: ``POST /v1/audio/activity``
    sessions.py   ActivitySessions: the open listens, each with its own state
    resampler.py  Resampler: a listen's audio at the model's rate, chunk by chunk
    base.py       What such an engine implements: a moment of sound in, how likely speech is out.
"""
