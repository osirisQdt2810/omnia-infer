"""The engines' own server processes, each started by module path from an engine's command.

    common/      the worker HTTP front, its arguments, the process title, assets, audio
    stt/         faster-whisper (``/v1/audio/transcriptions``)
    tts/         Kokoro, Piper, VietTTS (``/v1/audio/speech``)
    embeddings/  sentence-transformers on ONNX (``/v1/embeddings``)
    image/       diffusers (``/v1/images/generations``)
"""
