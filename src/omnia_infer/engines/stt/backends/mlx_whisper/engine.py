"""mlx-whisper: Whisper on Apple silicon's GPU (Metal), served by ``python -m
omnia_infer.engines.stt.worker --engine mlx_whisper`` (0.20, D35).

GPU mode on macOS/arm64/metal only; a CPU, and every other GPU, keep faster-whisper. One
request at a time (``Batching.NONE``, the worker's lock) and no load gauges (D11), both
inherited. Its env is its own (mlx, numba, PyAV; torch left out of the lock), on the same
provisioned Python 3.13 as the ``mlx`` text engine.

Holds: ``MlxWhisperOptions``, ``MlxWhisperEngine``.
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

#: mlx_whisper's checked-in lock is resolved for exactly this interpreter (``uv pip compile
#: --python-version 3.13``): a gateway running any other Python gets a provisioned 3.13.
_PYTHON_RANGE = PythonRequirement((3, 13), (3, 14))


def _plan(env: "Environment") -> InstallPlan:
    return InstallPlan((
        _PYTHON_RANGE,
        PipLockRequirement("mlx_whisper", env.platform.os, env.platform.arch,
                           env.platform.accelerator, download_mib=130),
    ))


@dataclasses.dataclass(frozen=True)
class MlxWhisperOptions:
    #: The weights' folder under ``<models>/stt`` (``"<id>/mlx"``), or an absolute path.
    model: str
    #: The most MiB MLX keeps in its buffer cache beyond what it uses: keeps the process near
    #: its declared need between requests.
    cache_limit_mib: int = 256
    #: The spoken language, forced (an English-only model whose id has no ``.en``, such as
    #: Distil-Whisper large-v3); "" lets the request say, or the model detect it.
    language: str = ""

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError('no model to serve: set model = "<folder>"')
        if self.cache_limit_mib < 0:
            raise ValueError("cache_limit_mib must be 0 or more")


@register_engine("mlx_whisper")
class MlxWhisperEngine(SpeechToTextEngine):
    label: ClassVar[str] = "mlx-whisper"
    Options = MlxWhisperOptions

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
