"""``OcrEngine``: what every engine of this kind offers the gateway. A page's image in, its text and
layout out (1.6, D51)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

from omnia_infer import envs
from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.engines.base import EngineSupport, WorkerEngine

if TYPE_CHECKING:
    from omnia_infer.core.contracts.engine.launch import WorkerLaunch
    from omnia_infer.core.devices import Device
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.engines.launch import EngineEnv, ServedModel

_LOG = logging.getLogger(__name__)


class OcrEngine(WorkerEngine):
    """A page's image in, its text and layout out.

    Which one reads is the catalog's order; ``OMNIA_INFER_OCR_READER`` (1.6) still says whether
    what the system brings may (``model``: no)."""

    kind: ClassVar[Kind] = Kind.OCR
    #: Whether it reads with what the system brings, not with a model that is fetched.
    native: ClassVar[bool] = False

    def support(self, mode: Mode, env: "Environment") -> EngineSupport:
        if self.native and envs.OMNIA_INFER_OCR_READER == "model":
            return EngineSupport(supported=False, viable=False, reason_code="no_build",
                                 reason="this server is told to read with a model "
                                        "(OMNIA_INFER_OCR_READER=model)")
        return super().support(mode, env)

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> "WorkerLaunch":
        if not self.native and envs.OMNIA_INFER_OCR_READER == "native":
            _LOG.warning("[%s] OMNIA_INFER_OCR_READER=native: no native reader runs here; reading "
                         "with the model", model.id)
        return super().launch(model, device, env, port)
