"""NeMo: NVIDIA's speech models on a CUDA GPU, served by ``python -m omnia_infer.engines.stt.worker
--engine nemo`` (1.5, D50): Nemotron Speech Streaming, a cache-aware FastConformer transducer
that transcribes live as well as whole files.

GPU mode on Linux x86_64 with CUDA only (NeMo's own platform; Windows has no supported build). One
request at a time (``Batching.NONE``, the worker's lock), no load gauges, both inherited. Its env
is its own (nemo_toolkit[asr] 3.1 and torch 2.9.1 for CUDA 12.6, the same torch as vLLM's), on
a provisioned Python 3.12 (NeMo's newest). The weights are one ``.nemo`` archive; the live
decoder's window sits in the variant's ``additional_config`` (``stt.nemo``:
``stream_context``).

Holds: ``NemoOptions``, ``NemoEngine``.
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

#: Its lock is resolved for exactly this interpreter (NeMo 3.1 supports up to 3.12).
_PYTHON_RANGE = PythonRequirement((3, 12), (3, 13))


def _plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "nemo", env.platform.os, env.platform.arch, "cuda", download_mib=3600)))


@dataclasses.dataclass(frozen=True)
class NemoOptions:
    #: The weights' folder under ``<models>/stt`` (``"<id>/nemo"``), or an absolute path.
    model: str
    #: The spoken language, forced ("en" for an English-only model); "" lets it be.
    language: str = ""

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError('no model to serve: set model = "<folder>"')


@register_engine("nemo")
class NemoEngine(SpeechToTextEngine):
    label: ClassVar[str] = "NeMo"
    Options = NemoOptions

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.GPU, _plan, PlatformPattern("linux", "x86_64", "cuda")),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        options = self.check_options(model)
        argv = self._worker_argv(model, env, port, self.model_dir(options.model, env),
                                 "--device", "cuda", *self._language_flag(options.language))
        # Offline: NeMo never fetches a tokenizer or a config the archive does not hold.
        return WorkerLaunch(argv=argv, env={"HF_HUB_OFFLINE": "1"})

    def weights_options(self, weights_dir, variant) -> dict:
        return self._folder_options(weights_dir, variant)
