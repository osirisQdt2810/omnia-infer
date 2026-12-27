"""``FakeEngine``: an engine whose replica is a real process, a :class:`FakeEngineServer`, so the
agent seam is tested end to end with no GPU and no model. It declares vLLM's own gauges, so the
production declaration is the one read. Never registered: no catalog, lock or ``/admin/engines``
ever sees it."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from omnia_infer.core.contracts.engine.gauges import EngineGauges
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.engines.base import Batching
from omnia_infer.engines.text.backends.vllm.engine import VllmEngine
from omnia_infer.engines.text.base import TextEngine

if TYPE_CHECKING:
    from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
    from omnia_infer.core.devices import Device

#: The repository root: where ``tests.fakes.engine_server`` is importable from.
ROOT = Path(__file__).resolve().parents[2]


def fake_engine(pid: int) -> bool:
    """Whether ``pid`` is a replica this run started, still: a number is given away again."""
    if os.name != "posix":
        return False  # a Windows job ended it with its owner
    said = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True)
    return f"engine_server --owner {os.getpid()} " in said.stdout


class FakeEngine(TextEngine):
    name: ClassVar[str] = "fake"
    label: ClassVar[str] = "fake engine"
    batching: ClassVar[Batching] = Batching.CONTINUOUS
    gauges: ClassVar[EngineGauges] = VllmEngine.gauges

    def __init__(self, *, load_seconds: float = 0.0, tokens: int = 8, delay: float = 0.0) -> None:
        self.load_seconds = load_seconds
        self.tokens = tokens
        self.delay = delay

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        argv = (sys.executable, "-m", "tests.fakes.engine_server", "--owner", str(os.getpid()),
                "--port", str(port),
                "--model", model.id, "--load-seconds", str(self.load_seconds),
                "--tokens", str(self.tokens), "--delay", str(self.delay))
        return WorkerLaunch(argv=argv, env={"PYTHONPATH": str(ROOT)}, health_path="/health",
                            device_mib=model.required_mib, gauges=self.gauges)
