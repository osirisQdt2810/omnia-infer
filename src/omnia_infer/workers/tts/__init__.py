"""The TTS workers: piper, kokoro, viet-tts — each a synthesizer behind one common front.

    piper_worker.py     PiperWorker: piper-tts, CPU, one voice's ``.onnx`` + ``.onnx.json``
    kokoro_worker.py    KokoroWorker: Kokoro-82M, 54 English voices (moved from Omnia's
                        ``kokoro_server.py``, pins byte for byte)
    viet_tts_worker.py  VietTtsWorker: open Vietnamese TTS (``dangvansam/viet-tts``)
    tts_main.py         main(): the process entry point, ``--engine piper|kokoro|viet_tts``
"""
