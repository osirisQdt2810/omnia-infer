"""Speech-recognition models: Whisper, converted for faster-whisper (CTranslate2), moved from
0.5's ``managed/pins/models/speech_models.py`` (itself identical to Omnia's own
``speech_server.py`` pins); their files are the manifest's ``[[weights]]`` rows (``WEIGHTS``,
D39): ``whisper-<name>/ct2`` and ``whisper-<name>/mlx``.

Since 0.20 (D35) every id also has an MLX variant for Apple silicon's GPU (mlx-whisper): fp16
from ``mlx-community``'s conversions, except large-v3, which runs 8-bit only (fp16 would need
over 4 GB of unified memory; every variant stays within 3300 MiB, so it fits beside a 4B chat
model on a 16 GB Mac). Its files go to ``mlx/`` inside the model's folder: both variants write a
``config.json``. Each MLX variant's need is the worker's measured peak footprint on an M4
(Apple's ``phys_footprint_peak``, a 30 s clip with word timestamps) times 1.15, rounded up to
100 MiB; a ``.en`` model needs what its multilingual twin does.
"""

from __future__ import annotations

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.devices.machine import PlatformPattern
from omnia_infer.inference.catalog.entries.weights import WEIGHTS
from omnia_infer.inference.catalog.models import ModeFit, ModelSpec, ModelVariant

#: Where the MLX variant runs: Apple silicon's GPU, nowhere else.
_APPLE_GPU = PlatformPattern("macos", "arm64", "metal")


def _whisper(name: str, *, cpu: ModeFit, gpu: ModeFit, mlx_mib: int) -> ModelSpec:
    """``whisper-<name>``: faster-whisper's variant, and the MLX one needing ``mlx_mib``. The
    MLX files go to ``mlx/`` inside the model's folder (its ``[[weights]]`` row's ``folder``),
    apart from faster-whisper's: both write ``config.json``."""
    model_id = f"whisper-{name}"
    faster_whisper = ModelVariant(engine="faster_whisper", modes=(Mode.CPU, Mode.GPU),
                                  assets=WEIGHTS[f"{model_id}/ct2"],
                                  fit={Mode.CPU: cpu, Mode.GPU: gpu})
    mlx = ModelVariant(engine="mlx_whisper", modes=(Mode.GPU,), platforms=(_APPLE_GPU,),
                       assets=WEIGHTS[f"{model_id}/mlx"], fit={Mode.GPU: ModeFit(mlx_mib)})
    return ModelSpec(
        id=model_id, kind=Kind.STT, name=f"Whisper {name}", licence="MIT",
        family="Whisper", size_label=name,
        language="en" if name.endswith(".en") else "multilingual",
        variants=(faster_whisper, mlx))


SPEECH_MODELS: tuple[ModelSpec, ...] = (
    _whisper("tiny", cpu=ModeFit(300), gpu=ModeFit(500), mlx_mib=800),
    _whisper("tiny.en", cpu=ModeFit(300), gpu=ModeFit(500), mlx_mib=800),
    _whisper("base", cpu=ModeFit(400), gpu=ModeFit(700), mlx_mib=1000),
    _whisper("base.en", cpu=ModeFit(400), gpu=ModeFit(700), mlx_mib=1000),
    _whisper("small", cpu=ModeFit(900), gpu=ModeFit(1400), mlx_mib=1800),
    _whisper("small.en", cpu=ModeFit(900), gpu=ModeFit(1400), mlx_mib=1800),
    _whisper("medium", cpu=ModeFit(2000), gpu=ModeFit(2900), mlx_mib=3100),
    _whisper("medium.en", cpu=ModeFit(2000), gpu=ModeFit(2900), mlx_mib=3100),
    _whisper("large-v3", cpu=ModeFit(3800, viable=False), gpu=ModeFit(4700), mlx_mib=3300),
    _whisper("large-v3-turbo", cpu=ModeFit(2000, viable=False), gpu=ModeFit(2500), mlx_mib=2900),
)
