"""The voice-activity worker, run by ``python -m omnia_infer.engines.vad.worker``: live audio in,
how likely each moment of it is speech out (1.7, D52).

    __main__.py   the process entry point: ``app.main()``
    app.py        ActivityApp, main(), parse_args(): the ``POST /v1/audio/activity`` front;
                  ``--detector`` picks the detector
    sessions.py   ActivitySessions, RequestError: the open listens, each with its own state
    resampler.py  Resampler: a listen's audio at the model's rate, chunk by chunk
    detector.py   What such an engine implements: a moment of sound in, how likely speech is out.
"""
