"""sherpa-onnx inside its environment (1.2).

    recogniser.py  Runs one of its models, a long recording piece by piece.
    families.py    The model families it runs, a row each.
"""

from omnia_infer.engines.stt.backends.sherpa_onnx.worker.recogniser import SherpaOnnxRecogniser

__all__ = ["SherpaOnnxRecogniser"]
