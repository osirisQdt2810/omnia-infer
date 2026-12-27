"""``rapidocr``: PP-OCRv6 on ONNX Runtime, every platform's CPU.

    reader.py  ``RapidOcrReader``: PP-OCRv6 (text detection, then recognition) on ONNX Runtime,
               through RapidOCR, on any platform's CPU (1.6, D51).
"""

from omnia_infer.engines.ocr.worker.readers.ppocr.reader import RapidOcrReader

__all__ = ["RapidOcrReader"]
