"""Image engines: pictures made, and text read off them.

    diffusers.py   DiffusersEngine: SDXL-Turbo and the like, CUDA/ROCm/Metal (no CPU build)
    rapidocr.py    RapidOcrEngine: text read off a page (kind ``ocr``, 1.6), PP-OCRv6 on any
                   CPU and Apple's Vision on macOS
"""

from omnia_infer.inference.engines.image.diffusers import DiffusersEngine
from omnia_infer.inference.engines.image.rapidocr import RapidOcrEngine

__all__ = ["DiffusersEngine", "RapidOcrEngine"]
