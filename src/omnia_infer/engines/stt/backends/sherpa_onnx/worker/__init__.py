"""``sherpa_onnx``: Parakeet TDT int8 and Moonshine on a CPU (1.2).

    recogniser.py  Runs one of these models, a long recording piece by piece.
"""

from omnia_infer.engines.stt.backends.sherpa_onnx.worker.recogniser import SherpaOnnxRecogniser

__all__ = ["SherpaOnnxRecogniser"]
