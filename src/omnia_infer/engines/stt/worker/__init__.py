"""What every speech recogniser runs.

    front.py            TranscriptionFront: ``POST /v1/audio/transcriptions``, ``.../score`` and
                        ``.../stream``
    transcription.py    Transcriber: a request's form, checked; the recogniser asked; its reply
    transcript_rows.py  TranscriptRows, RecognisedSegment, RecognisedWord, RecognisedInfo: segments
                        and words as OpenAI-shaped rows
    audio.py            PcmDecoder, PyAvCompat, SilenceSplitter: a request's audio as 16 kHz mono
                        samples, and a long take in pieces
    streaming/          the live transcriptions that are open, and what decodes one
    base.py             What such an engine implements: sound in, words out.
"""
