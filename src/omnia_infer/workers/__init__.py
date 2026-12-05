"""The engines' own server processes, each started by module path from an engine's command
(``python -m omnia_infer.workers.titled <title> <module> ...``).

    titled.py            runs a worker's ``main()`` under a neutral process title
    whisper_server.py    WhisperServer: the speech-recognition process (``/v1/audio/...``)
    diffusers_server.py  DiffusersServer: the text-to-image process (``/v1/images/...``)
    speech/              the speech worker's model and reply rows (faster-whisper)
    images/              the image worker's model (diffusers)
"""
