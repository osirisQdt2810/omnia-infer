"""What every speech recogniser runs.

    base.py             What such an engine implements: sound in, words out.
    whisper/            For the engines that run a Whisper model.
    pieces/             For a model that takes only so much sound at once.
    api.py              TranscriptionApi: ``POST /v1/audio/transcriptions``, ``.../score`` and
                        ``.../stream``
    transcription.py    Transcriber: a request's form, checked; the recogniser asked; its reply
    transcript_rows.py  TranscriptRows, RecognisedSegment, RecognisedWord: segments and words as
                        OpenAI-shaped rows
    audio.py            PcmDecoder: a request's audio as 16 kHz mono samples
    streaming/          the live transcriptions that are open, and what decodes one
"""
