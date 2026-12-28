"""``FakeCluster``: a host of fake GPUs, each with its own real agent process (``omnia-infer agent
--fake-devices``), and one for the CPU; the coordinator (directory, control app, fleet, model
manager over a ``RemoteAgent``) in the test's own loop; models whose replicas are real
``FakeEngineServer`` processes the agents start. Short leases, so a loss shows in a second."""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar, Optional

from omnia_infer.bootstrap.commands.node.agent.command import AgentCommand
from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.agents import AgentFleet, AgentSpec, RemoteAgent
from omnia_infer.coordinator.model_manager import ModelManager
from omnia_infer.coordinator.replicas.pool import ReplicaPool
from omnia_infer.core.contracts.agent.protocol import AGENT_WIRE
from omnia_infer.engines.launch import EngineEnv, ServedModel
from tests.fakes.asking import to_model
from tests.fakes.coordinator import FakeCoordinator
from tests.fakes.engine import FakeEngine
from tests.helpers import gpu, until


class QuickFleet(AgentFleet):
    watch_seconds: ClassVar[float] = 0.05
    restart_seconds: ClassVar[float] = 0.5
    stop_grace_seconds: ClassVar[float] = 15.0


class FakeCluster:
    gpu_mib: ClassVar[int] = 24000
    #: How long a request may wait for its model to load: a slow CI runner takes long to start
    #: a fresh process.
    load_wait_seconds: ClassVar[float] = 120.0

    def __init__(self, home: Path, gpus: int = 3, *, lease: float = 1.0,
                 heartbeat: float = 0.2, poll: float = 0.5,
                 control_urls: Optional[dict[str, str]] = None) -> None:
        """``control_urls``: an agent id -> the URL it dials instead of the coordinator's (a
        ``FaultProxy`` in front of it)."""
        self.home = home
        self.coordinator = FakeCoordinator(lease=lease, heartbeat=heartbeat, poll=poll)
        self.directory = self.coordinator.directory
        self.control_urls = control_urls or {}
        specs = [AgentSpec(f"nvidia-{i}", "nvidia", (i,)) for i in range(gpus)]
        specs.append(AgentSpec("cpu", "cpu"))
        self.devices: dict[str, Path] = {}
        for spec in specs:
            listed = ([gpu(i, total=self.gpu_mib) for i in spec.indices] if spec.indices
                      else [gpu(0, backend="cpu", total=65536)])
            path = home / f"devices-{spec.agent_id}.json"
            path.write_text(json.dumps([AGENT_WIRE.encode(d) for d in listed]))
            self.devices[spec.agent_id] = path
        self.fleet = QuickFleet(specs, self._command_line, self.directory,
                                secret=self.coordinator.secret, logs_dir=home / "logs")
        self.manager = ModelManager({}, max_gpus=gpus, load_wait_seconds=self.load_wait_seconds,
                                    agent_factory=lambda replicas: RemoteAgent(
                                        self.directory, slices=("nvidia", "cpu"),
                                        processes=replicas))
        self.directory.on_lost(lambda _agent_id: self.manager.revive())
        self.specs = tuple(specs)

    def _command_line(self, spec: AgentSpec, url: str) -> list[str]:
        return [*AgentCommand.command_line(spec, self.control_urls.get(spec.agent_id, url),
                                           home=self.home),
                "--fake-devices", str(self.devices[spec.agent_id])]

    async def start(self) -> None:
        await self.coordinator.start()
        await self.fleet.start(self.coordinator.url)
        await until(lambda: self.directory.counts()[0] == len(self.specs), timeout=60)

    async def stop(self) -> None:
        self.directory.close()
        await self.fleet.stop()
        await self.manager.shutdown()
        await self.coordinator.stop()
        self.print_logs()

    def print_logs(self, lines: int = 40) -> None:
        """The tail of every agent's and engine's log, for a failed test's report."""
        for log in sorted((self.home / "logs").glob("*.log")) + sorted(
                (self.home / "state" / "logs").glob("*.log")):
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
            print(f"--- {log.name}", *tail, sep="\n")

    def model(self, model_id: str, mib: int = 16000, *, max_concurrency: int = 2,
              tokens: int = 8, delay: float = 0.0) -> ReplicaPool:
        """A text model on the GPUs whose replicas are fake engines answering ``tokens`` tokens,
        ``delay`` seconds apart."""
        served = ServedModel(id=model_id, kind="text", mode="gpu", required_mib=mib)
        engine = FakeEngine(tokens=tokens, delay=delay)
        env = EngineEnv(self.home, self.home)

        def launch(port, device, offload):
            return engine.launch(served, device, env, port)

        pool = ReplicaPool(model_id, mib, launch_factory=launch,
                          max_concurrency=max_concurrency, resend_unsent=True)
        pool.resend_pause_seconds = 0.05
        self.manager.register(ModelRef(model_id, Mode.GPU), "text", pool, "nvidia", "fake")
        return pool

    async def chat(self, model_id: str, max_tokens: Optional[int] = None) -> str:
        body = json.dumps({"model": model_id, "messages": [{"role": "user", "content": "hi"}],
                           **({"max_tokens": max_tokens} if max_tokens else {})}).encode()
        response, _replica = await to_model(
            self.manager, ModelRef(model_id, Mode.GPU), "POST", "/v1/chat/completions", body,
            {"content-type": "application/json"})
        assert response.status_code == 200, response.text
        return response.json()["choices"][0]["message"]["content"]

    def agent_of(self, device_id: str) -> str:
        return next(s.agent_id for s in self.specs
                    if s.indices and f"{s.slice_name}:{s.indices[0]}" == device_id)

    def tree(self, agent_id: str):
        return next(m.tree for m in self.fleet._members if m.spec.agent_id == agent_id)
