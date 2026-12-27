"""The speech-recognition worker, run by ``python -m omnia_infer.engines.stt.worker --engine
<name>``: one model behind one :class:`~omnia_infer.engines.stt.worker.Recogniser` (D45).

    __main__.py         the process entry point: ``app.main()``
    app.py              SpeechApp, main(), parse_args(), recogniser_for(): a WorkerServer front for
                        ``POST /v1/audio/...``; ``--engine`` picks the recogniser
    transcription.py    SpeechWorker, RecognitionRequest, RequestError: one model, loaded once
    audio.py            PcmDecoder, PyAvCompat, SilenceSplitter: a request's audio as 16 kHz mono
                        samples, and a long take in pieces
    transcript_rows.py  TranscriptRows, RecognisedSegment, RecognisedWord, RecognisedInfo: segments
                        and words as OpenAI-shaped rows
    stream_sessions.py  StreamSessions: the open live transcriptions, ``POST /v1/audio/stream``
                        (1.5, D50)
    streaming/          a live transcription's decoder: the Streamer ABC, the generic one
    phonemes/           the reference G2P for a phoneme recogniser: Phonemizer and its selector
    recogniser.py       What such an engine implements: sound in, words out.
"""
