"""Layer 2: what an engine is. Imports only ``core`` and ``devices`` (strict, §3.2).

    base.py            Engine (ABC), Batching, EngineSupport, ENGINES, register_engine; the
                       kind bases
    launch.py          ServedModel, EngineEnv, WorkerLaunch, HostPaths, InsufficientMemory:
                       the launch contract with serving
    gauges.py          EngineGauges, EngineLoad: where an engine publishes one replica's load,
                       and that load read in one shape (§6.5, D12)
    options.py         EngineOptions, NoOptions: a model's ``[models.options]`` -> its Options
    platform_build.py  PlatformBuild: mode × PlatformPattern -> InstallPlan, checks
    requirements.py    Requirement and its kinds, InstallPlan: what an engine needs installed
    pins.py            BINARIES, GPU_LIBS, PYTHON_BUILDS: the upstream pins, generated from
                       ``deploy/deps/manifest.toml`` (D39)
    text/, stt/, tts/, embeddings/, image/   the concrete engines, by kind (image/ also
                       holds the engine that reads text off a page, kind ``ocr``, 1.6; stt/ the
                       one that says where a recording is speech, kind ``vad``, 1.7)
    kv/                an engine's KV events, from its own wire to ``omnia.kv.v1`` (D25):
                       EngineKvEvents, BlockKeys, the ZMTP and MessagePack readers
    locks/             package data: ``<engine>/<os>-<arch>-<accel>.txt``
"""
# Importing every kind package runs its engines' @register_engine decorators.
from omnia_infer.inference.engines import embeddings, image, stt, text, tts  # noqa: F401
from omnia_infer.inference.engines.base import (
    ENGINES,
    Batching,
    EmbeddingEngine,
    Engine,
    EngineSupport,
    ImageEngine,
    OcrEngine,
    SpeechToTextEngine,
    TextEngine,
    TextToSpeechEngine,
    VoiceActivityEngine,
    register_engine,
)
from omnia_infer.inference.engines.gauges import EngineGauges, EngineLoad
from omnia_infer.inference.engines.kv import EngineKvEvents
from omnia_infer.inference.engines.launch import (
    EngineEnv,
    HostPaths,
    InsufficientMemory,
    ServedModel,
    WorkerLaunch,
)
from omnia_infer.inference.engines.options import EngineOptions, NoOptions
from omnia_infer.inference.engines.platform_build import PlatformBuild
from omnia_infer.inference.engines.requirements import (
    BinaryRequirement,
    GpuLibsRequirement,
    InstallPlan,
    PipLockRequirement,
    PythonRequirement,
    Requirement,
)

__all__ = ["ENGINES", "Batching", "BinaryRequirement", "EmbeddingEngine", "Engine", "EngineEnv",
           "EngineGauges", "EngineKvEvents", "EngineLoad", "EngineOptions", "EngineSupport",
           "GpuLibsRequirement", "HostPaths", "ImageEngine", "InstallPlan", "InsufficientMemory",
           "NoOptions", "OcrEngine", "PipLockRequirement", "PlatformBuild", "PythonRequirement",
           "Requirement", "ServedModel", "SpeechToTextEngine", "TextEngine", "TextToSpeechEngine",
           "VoiceActivityEngine", "WorkerLaunch", "register_engine"]
