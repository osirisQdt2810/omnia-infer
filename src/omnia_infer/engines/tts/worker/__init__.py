"""What every text-to-speech engine runs.

    base.py     What such an engine implements: text in, sound out.
    api.py      SpeechApi: ``POST /v1/audio/speech``, ``GET /v1/audio/voices``
    encoder.py  AudioEncoder: raw samples as mp3, wav, ...
"""
