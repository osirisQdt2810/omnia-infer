"""Engines that turn speech into text.

    faster_whisper/  Whisper, on any processor or an NVIDIA card.
    mlx_whisper/     Whisper, on a Mac's graphics chip.
    nemo/            NVIDIA's own speech models, on an NVIDIA card.
    parakeet_mlx/    Parakeet, on a Mac's graphics chip.
    sherpa_onnx/     Small, fast speech models, on a processor.
    wav2vec2_onnx/   Hears sounds instead of words, to check pronunciation.
    worker/          What all speech-to-text engines share inside their own environments.
    base.py          What all speech-to-text engines have in common.
"""
