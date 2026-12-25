"""Speech-to-text engines, each behind one recogniser of the same name in the speech worker (D45).

    faster_whisper.py   FasterWhisperEngine: Whisper on CTranslate2, CPU everywhere, CUDA on GPU
    mlx_whisper.py      MlxWhisperEngine: Whisper on MLX, Apple silicon's GPU (0.20)
    nemo.py             NemoEngine: NeMo's streaming FastConformer on a CUDA GPU (1.5)
    parakeet_mlx.py     ParakeetMlxEngine: Parakeet TDT on MLX, Apple silicon's GPU (1.2)
    sherpa_onnx.py      SherpaOnnxEngine: int8 ONNX Parakeet and Moonshine on a Mac's CPU (1.2)
    silero.py           SileroEngine: kind ``vad``, where a recording is speech, with a
                        worker of its own (Silero VAD, any CPU, 1.7)
    wav2vec2_onnx.py    Wav2Vec2OnnxEngine: a phoneme recogniser on a Mac's CPU (1.2, D46)
"""

from omnia_infer.inference.engines.stt.faster_whisper import FasterWhisperEngine
from omnia_infer.inference.engines.stt.mlx_whisper import MlxWhisperEngine
from omnia_infer.inference.engines.stt.nemo import NemoEngine
from omnia_infer.inference.engines.stt.parakeet_mlx import ParakeetMlxEngine
from omnia_infer.inference.engines.stt.sherpa_onnx import SherpaOnnxEngine
from omnia_infer.inference.engines.stt.silero import SileroEngine
from omnia_infer.inference.engines.stt.wav2vec2_onnx import Wav2Vec2OnnxEngine

__all__ = ["FasterWhisperEngine", "MlxWhisperEngine", "NemoEngine", "ParakeetMlxEngine",
           "SherpaOnnxEngine", "SileroEngine", "Wav2Vec2OnnxEngine"]
