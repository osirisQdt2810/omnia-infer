"""The model that hears speech (1.7, D52): Silero VAD says where a live recording is speech. Its own
ONNX file, from the project's release tag, read on any CPU."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.library.catalog.entries.weights import WEIGHTS
from omnia_infer.library.catalog.models import ModeFit, ModelSpec, ModelVariant

VAD_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="silero-vad", kind=Kind.VAD, name="Silero VAD", licence="MIT",
        language="multilingual", family="Silero VAD",
        variants=(ModelVariant(
            engine="silero", modes=(Mode.CPU,),
            assets=WEIGHTS["silero-vad/onnx"],
            fit={Mode.CPU: ModeFit(100)}),),
    ),
)
