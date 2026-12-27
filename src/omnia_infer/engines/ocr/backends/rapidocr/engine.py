"""rapidocr: text read off a page image (kind ``ocr``, 1.6, D51), served by ``python -m
omnia_infer.engines.ocr.worker``: PP-OCRv6 on ONNX Runtime through RapidOCR on every platform's CPU,
and Apple's Vision framework on macOS, the faster of the two there (the worker's ``--reader``,
from ``OMNIA_INFER_OCR_READER``).

The model's two ONNX files are its pinned weights, fetched like any other model's into
``<models>/ocr/<id>``; Vision needs none, but the model reader is the fallback a Mac's
``--reader model`` (or a failed Vision import) runs, so a Mac fetches them too (25 MB).
"""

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
from omnia_infer.engines.ocr.base import OcrEngine

if TYPE_CHECKING:
    from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
    from omnia_infer.core.devices import Device
    from omnia_infer.core.devices.compatibility.environment import Environment

#: rapidocr's checked-in locks are resolved for exactly this interpreter.
_PYTHON_RANGE = PythonRequirement((3, 13), (3, 14))


def _plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "rapidocr", env.platform.os, env.platform.arch, "cpu", download_mib=110)))


@register_engine("rapidocr")
class RapidOcrEngine(OcrEngine):
    label: ClassVar[str] = "text recognition"

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.CPU, _plan, PlatformPattern.ANY),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        from omnia_infer import envs

        argv = (str(env.python), "-m", "omnia_infer.engines.ocr.worker",
                "--model-dir", str(env.model_cache / "ocr" / model.id), "--model-id", model.id,
                "--reader", envs.OMNIA_INFER_OCR_READER,
                "--host", "127.0.0.1", "--port", str(port))
        return WorkerLaunch(argv=argv)
