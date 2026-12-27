"""This engine inside its environment: two readers, and which one reads.

    reader.py  MachineReader: the one of the two that this machine runs
    ppocr/     PP-OCRv6 on ONNX Runtime, on any processor
    apple/     Apple's Vision framework, on a Mac
"""

from omnia_infer.engines.ocr.backends.rapidocr.worker.reader import MachineReader

__all__ = ["MachineReader"]
