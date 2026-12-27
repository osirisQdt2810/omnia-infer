"""all-MiniLM-L6-v2 on ONNX Runtime: CPU only, everywhere (moved from Omnia's ``speech_server.py``
``Embedder``)."""

from __future__ import annotations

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
from omnia_infer.engines.embeddings.base import EmbeddingEngine

if TYPE_CHECKING:
    from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
    from omnia_infer.core.devices import Device
    from omnia_infer.core.devices.compatibility.environment import Environment

#: sentence_onnx's checked-in lock is resolved for exactly this interpreter (``uv pip compile
#: --python-version 3.13``): a gateway running any other Python must get a provisioned 3.13
#: instead of handing its own interpreter to pip.
_PYTHON_RANGE = PythonRequirement((3, 13), (3, 14))


def _plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "sentence_onnx", env.platform.os, env.platform.arch, "cpu", download_mib=30)))


@register_engine("sentence_onnx")
class SentenceOnnxEngine(EmbeddingEngine):
    label: ClassVar[str] = "sentence vectors"

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.CPU, _plan, PlatformPattern.ANY),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        model_dir = env.model_cache / "embeddings" / "all-minilm-l6-v2"
        argv = (str(env.python), "-m", "omnia_infer.engines.embeddings.worker",
               "--model-dir", str(model_dir), "--model-id", model.id, "--host", "127.0.0.1",
               "--port", str(port))
        return WorkerLaunch(argv=argv)

    def dimensions(self, spec) -> int:
        return 384
