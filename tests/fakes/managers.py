"""``local_manager``: a ``ModelManager`` over this machine, in this process: what ``serve`` builds
on a desktop."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Mapping

from omnia_infer.agent.local.in_process import LocalAgent
from omnia_infer.agent.processes.engine_process import ProcessHost
from omnia_infer.coordinator.model_manager import ModelManager


def local_manager(probes: Mapping[str, Any], *, exclusive: bool = False,
                  user_exclusive: bool = True, **settings: Any) -> ModelManager:
    held = dict(probes)
    host = ProcessHost(Path(tempfile.gettempdir()))
    return ModelManager(held, agent_factory=lambda replicas: LocalAgent(
        held, host, exclusive=exclusive, user_exclusive=user_exclusive, processes=replicas),
                        **settings)
