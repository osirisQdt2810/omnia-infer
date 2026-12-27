"""``local_manager``: a ``ModelManager`` over this machine, in this process: what ``serve`` builds
on a desktop."""

from __future__ import annotations

from typing import Any, Mapping

from omnia_infer.agent.local.in_process import LocalAgent
from omnia_infer.coordinator.model_manager import ModelManager


def local_manager(probes: Mapping[str, Any], *, exclusive: bool = False,
                  user_exclusive: bool = True, **settings: Any) -> ModelManager:
    held = dict(probes)
    return ModelManager(held, agent_factory=lambda workers: LocalAgent(
        held, exclusive=exclusive, user_exclusive=user_exclusive, workers=workers), **settings)
