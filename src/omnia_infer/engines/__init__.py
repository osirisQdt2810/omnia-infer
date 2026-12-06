"""The domain: what an engine is. Never imports ``api``, ``services``, ``serving`` or
``install`` at runtime (§3.2) — only under ``TYPE_CHECKING``, for an annotation.

    engine.py          Engine (ABC): stateless — the running thing is a Worker
    registry.py         EngineRegistry + ENGINES + @register_engine
    engine_support.py   EngineSupport: per mode supported | viable | reason_code | backend
    worker_launch.py    WorkerLaunch: argv, env, health path, ready timeout, concurrency
    options.py          EngineOptions: a model's ``[models.options]`` -> its engine's Options
    platform_build.py   PlatformBuild: mode × PlatformPattern -> InstallPlan, checks
    requirements/        what an engine needs installed, per mode (value objects)
    text/, stt/, tts/, embeddings/, image/   the concrete engines, by kind
    locks/               package data: ``<engine>/<os>-<arch>-<accel>.txt``
"""

# Importing every kind package runs its engines' @register_engine decorators.
from omnia_infer.engines import embeddings, image, stt, text, tts  # noqa: E402,F401
from omnia_infer.engines.engine import Engine
from omnia_infer.engines.engine_support import EngineSupport
from omnia_infer.engines.options import EngineOptions, NoOptions
from omnia_infer.engines.platform_build import PlatformBuild
from omnia_infer.engines.registry import ENGINES, register_engine
from omnia_infer.engines.worker_launch import WorkerLaunch

__all__ = ["ENGINES", "Engine", "EngineOptions", "EngineSupport", "NoOptions", "PlatformBuild",
           "WorkerLaunch", "register_engine"]
