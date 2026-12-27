"""parakeet-mlx: Parakeet TDT on Apple silicon's GPU (Metal), served by ``python -m
omnia_infer.engines.stt.worker --engine parakeet_mlx`` (1.2, D45).

GPU mode on macOS/arm64/metal only; its CPU twin is ``sherpa_onnx``'s int8 export. One request
at a time (``Batching.NONE``, the worker's lock), no load gauges, both inherited. Its env is its
own (parakeet-mlx, mlx, PyAV), on the provisioned Python 3.13; audio is decoded by PyAV, so no
ffmpeg binary is needed. Model options beyond where the weights are sit in the variant's
``additional_config`` (``stt.parakeet_mlx``: ``chunk_seconds``).

Holds: ``ParakeetMlxOptions``, ``ParakeetMlxEngine``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.builds.requirements import (
    InstallPlan,
    PipLockRequirement,
    PythonRequirement,
)
from omnia_infer.engines.stt.base import SpeechToTextEngine

if TYPE_CHECKING:
    from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
    from omnia_infer.core.devices import Device
    from omnia_infer.core.devices.compatibility.environment import Environment

#: Its lock is resolved for exactly this interpreter: a gateway on any other Python gets a
#: provisioned 3.13.
_PYTHON_RANGE = PythonRequirement((3, 13), (3, 14))


def _plan(env: "Environment") -> InstallPlan:
    return InstallPlan((
        _PYTHON_RANGE,
        PipLockRequirement("parakeet_mlx", env.platform.os, env.platform.arch,
                           env.platform.accelerator, download_mib=120),
    ))


@dataclasses.dataclass(frozen=True)
class ParakeetMlxOptions:
    #: The weights' folder under ``<models>/stt`` (``"<id>/mlx"``), or an absolute path.
    model: str
    #: The most MiB MLX keeps in its buffer cache beyond what it uses.
    cache_limit_mib: int = 256
    #: The spoken language, forced ("en" for an English-only model); "" lets it be.
    language: str = ""

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError('no model to serve: set model = "<folder>"')
        if self.cache_limit_mib < 0:
            raise ValueError("cache_limit_mib must be 0 or more")


@register_engine("parakeet_mlx")
class ParakeetMlxEngine(SpeechToTextEngine):
    label: ClassVar[str] = "parakeet-mlx"
    Options = ParakeetMlxOptions

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.GPU, _plan, PlatformPattern("macos", "arm64", "metal")),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        options = self.check_options(model)
        argv = self._worker_argv(model, env, port, self.model_dir(options.model, env),
                                 "--cache-limit-mib", str(options.cache_limit_mib),
                                 *self._language_flag(options.language))
        # Offline: a missing folder fails fast, never a download of weights nobody pinned.
        return WorkerLaunch(argv=argv, env={"HF_HUB_OFFLINE": "1"})

    def weights_options(self, weights_dir, variant) -> dict:
        return self._folder_options(weights_dir, variant)
