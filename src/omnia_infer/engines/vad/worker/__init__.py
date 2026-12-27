"""What every voice-activity engine runs.

    detector.py   VoiceDetector, DetectorState: what an engine implements
    front.py      ActivityFront: ``POST /v1/audio/activity``
    sessions.py   ActivitySessions: the open listens, each with its own state
    resampler.py  Resampler: a listen's audio at the model's rate, chunk by chunk
"""
