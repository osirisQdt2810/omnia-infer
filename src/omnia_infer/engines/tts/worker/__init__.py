"""What every text-to-speech engine runs.

    front.py    SpeechFront: ``POST /v1/audio/speech``, ``GET /v1/audio/voices``
    encoder.py  AudioEncoder: raw samples as mp3, wav, ...
    base.py     What such an engine implements: text in, sound out.
"""
