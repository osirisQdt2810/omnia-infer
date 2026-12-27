"""The text readers: the Reader ABC and one subpackage per reader, which the worker's
``--reader`` picks (1.6, D51).

    base.py    Reader (the ABC), READERS, register_reader, ReaderSelector, CHOICES
    ppocr/     RapidOcrReader: ``rapidocr``, PP-OCRv6 on ONNX Runtime, any platform's CPU
    apple/     AppleVisionReader: ``apple_vision``, Apple's Vision framework, macOS (native)

Importing the package registers every reader; each imports its runtime's packages inside its
methods only, so any platform's env imports all of them.
"""

from omnia_infer.engines.ocr.worker.readers.apple.backend import AppleVisionReader
from omnia_infer.engines.ocr.worker.readers.base import (
    CHOICES,
    READERS,
    Reader,
    ReaderSelector,
    register_reader,
)
from omnia_infer.engines.ocr.worker.readers.ppocr.backend import RapidOcrReader

__all__ = ["CHOICES", "READERS", "AppleVisionReader", "RapidOcrReader", "Reader",
           "ReaderSelector", "register_reader"]
