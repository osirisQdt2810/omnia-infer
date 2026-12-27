"""``apple_vision``: Apple's Vision framework, macOS's native reader.

    reader.py  ``AppleVisionReader``: Apple's Vision framework (``VNRecognizeTextRequest``, accurate
               level, language correction on) through PyObjC, macOS only (1.6, D51).
"""

from omnia_infer.engines.ocr.worker.readers.apple.reader import AppleVisionReader

__all__ = ["AppleVisionReader"]
