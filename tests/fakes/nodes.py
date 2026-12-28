"""``NodeCluster``: a gateway's coordinator in the test's loop and other "machines" as real node
agent processes (``omnia-infer agent --data-listen ...``), each with a scratch home of its own
(an install record and a library that hold the fake engine and its models), fake GPUs, its own
node token in a token file, and a ``FaultProxy`` in front of its control and of its data
connections. TLS both ways from a throwaway CA (``Certificates``). Replicas are real
``FakeEngineServer`` processes the nodes start. Short leases, so a loss shows in a second.

Holds: ``Certificates``, ``Node``, ``NodeCluster``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import ClassVar, Optional

import httpx
import trustme

import omnia_infer
from omnia_infer.bootstrap.commands.node.agent.command import AgentCommand
from omnia_infer.bootstrap.listener import SideListener
from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.agents import (
    AgentDirectory,
    AgentSpec,
    NodeRoutes,
    NodeTerms,
    RemoteAgent,
)
from omnia_infer.coordinator.agents.listener.app import AgentApp
from omnia_infer.coordinator.agents.listener.control import AgentControl, NodeTokens
from omnia_infer.coordinator.model_manager import ModelManager
from omnia_infer.coordinator.replicas.pool import ReplicaPool
from omnia_infer.core.contracts.agent.protocol import AGENT_WIRE, SECRET_ENV
from omnia_infer.core.contracts.engine.launch import HostPaths
from omnia_infer.core.devices import MachineProbe
from omnia_infer.core.devices.compatibility.environment import Environment
from omnia_infer.core.home import HomeLayout
from omnia_infer.core.home.tokens import TokenStore
from omnia_infer.core.process.base import ProcessTree
from omnia_infer.engines.launch import EngineEnv, ServedModel
from omnia_infer.library.install.state import InstallRecord, ModelLibrary
from tests.fakes.asking import to_model
from tests.fakes.engine import FakeEngine, fake_engine
from tests.fakes.fault_proxy import FaultProxy
from tests.helpers import fixed_port, gpu, until


class Certificates:
    """A CA, and one certificate for ``127.0.0.1`` (the gateway's and every node's)."""

    def __init__(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        ca = trustme.CA()
        self.ca = str(folder / "ca.pem")
        self.cert = str(folder / "host.pem")
        ca.cert_pem.write_to_path(self.ca)
        ca.issue_cert("127.0.0.1", "localhost").private_key_and_cert_chain_pem.write_to_path(
            self.cert)


class Node:
    """One node: its home, devices file, token file, fault proxies and agent process."""

    def __init__(self, name: str, home: Path, models: tuple[str, ...]) -> None:
        self.name = name
        self.home = HomeLayout(home)
        self.home.ensure()
        self.devices = home / "devices.json"
        self.token_file = home / "token"
        # Bound later by the agent process (again after a respawn): outside the ephemeral
        # range, so no listener this process opens on port 0 meanwhile takes it.
        self.data_port = fixed_port()
        self.control: Optional[FaultProxy] = None
        self.data: Optional[FaultProxy] = None
        self.tree: Optional[ProcessTree] = None
        record = InstallRecord(self.home.install_record_file)
        record.mark_installed("fake", "gpu", "test", omnia_infer.__version__)
        library = ModelLibrary(self.home.library_file)
        for model_id in models:
            folder = self.home.model_dir("text", model_id)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "weights.bin").write_bytes(b"fake")
            library.mark_weights(model_id, present=True, weights_dir=folder)

    def list_devices(self, used: int = 0, total: int = 24000, count: int = 2) -> None:
        """Its GPUs, ``used`` of each taken: read again at each look of its agent, so written
        whole and swapped in (an agent reading a half-written file would fail and exit)."""
        staged = self.devices.with_suffix(".staged")
        staged.write_text(json.dumps(
            [AGENT_WIRE.encode(gpu(i, used=used, total=total)) for i in range(count)]))
        os.replace(staged, self.devices)


class NodeCluster:
    #: How long a request may wait for its model to load on a slow runner.
    load_wait_seconds: ClassVar[float] = 120.0

    def __init__(self, folder: Path, holdings: dict[str, tuple[str, ...]], *,
                 lease: float = 1.0, max_gpus: int = 4, drain_seconds: float = 0.0) -> None:
        """``holdings``: each node's name -> the models it holds; ``drain_seconds``: what each
        node agent is started with (a stop drains first, 1.0; 0: at once)."""
        self.folder = folder
        self.lease = lease
        self.drain_seconds = drain_seconds
        self.certs = Certificates(folder / "certs")
        self.gateway = HomeLayout(folder / "gateway")
        self.gateway.ensure()
        self.tokens = TokenStore(self.gateway.node_tokens_file)
        # Bound at start() and again after restart_coordinator(): outside the ephemeral range.
        self.port = fixed_port()
        from omnia_infer.core.devices.base import device_probes

        device_probes()

        self.platform = Environment.from_report(MachineProbe().report()).platform.family
        self.nodes = {name: Node(name, folder / name, models)
                      for name, models in holdings.items()}
        for node in self.nodes.values():
            node.list_devices()
            node.token_file.write_text(self.tokens.issue(node.name))
        self.routes = NodeRoutes(verify=NodeRoutes.context(self.certs.ca),
                                 on_unreachable=lambda name, epoch: self.directory.lose(
                                     name, "unreachable", epoch=epoch),
                                 timeout=httpx.Timeout(600.0, connect=0.5))
        self._coordinator()
        self.manager = ModelManager({}, max_gpus=max_gpus,
                                    load_wait_seconds=self.load_wait_seconds,
                                    agent_factory=lambda replicas: RemoteAgent(
                                        self.directory, slices=("nvidia",), processes=replicas,
                                        agent_id="remote"))
        self.directory.on_lost(self._lost)

        #: The engines of nodes that were lost: nobody else ends those of a killed agent.
        self.left: set[int] = set()

    def _lost(self, name: str) -> None:
        self.left.update(self.directory.session(name).pids())
        self.manager.revive()

    def _coordinator(self) -> None:
        """A directory and the TLS listener the nodes dial (again, after a restart)."""
        self.directory = AgentDirectory(
            node_lease_seconds=self.lease, poll_seconds=0.5,
            terms=NodeTerms(NodeTerms.minor(omnia_infer.__version__), self.platform),
            routes=self.routes,
            paths=HostPaths(str(self.gateway.root), str(self.gateway.model_cache)),
            issued=lambda name: any(r["name"] == name for r in self.tokens.names()))
        control = AgentControl(self.directory, NodeTokens(self.tokens))
        self.listener = SideListener(AgentApp(control).build(), host="127.0.0.1",
                                     port=self.port, certfile=self.certs.cert,
                                     keyfile=self.certs.cert)

    # --- life -----------------------------------------------------------------------------------
    async def start(self) -> None:
        await self.listener.start()
        self.directory.start()
        for node in self.nodes.values():
            node.control = FaultProxy(self.port)
            node.data = FaultProxy(node.data_port)
            await node.control.start()
            await node.data.start()
            self.spawn(node.name)
        await self.registered(*self.nodes)

    async def registered(self, *names: str, after: int = 0) -> None:
        """Until each node holds a live session of an epoch after ``after``."""
        await until(lambda: all((s := self.directory.session(n)) is not None and not s.lost
                                and s.epoch > after for n in names), timeout=60)

    def spawn(self, name: str) -> None:
        node = self.nodes[name]
        spec = AgentSpec(name, "nvidia")
        argv = [*AgentCommand.command_line(spec, f"https://127.0.0.1:{node.control.port}",
                                           home=node.home.root),
                "--drain-seconds", str(self.drain_seconds),
                "--fake-devices", str(node.devices),
                "--data-listen", f"127.0.0.1:{node.data_port}",
                "--data-url", f"https://127.0.0.1:{node.data.port}",
                "--tls-cert", self.certs.cert, "--tls-key", self.certs.cert,
                "--ca", self.certs.ca, "--token-file", str(node.token_file)]
        env = {k: v for k, v in os.environ.items() if k != SECRET_ENV}
        node.home.logs_dir.mkdir(parents=True, exist_ok=True)
        with open(node.home.logs_dir / "agent.log", "ab") as log:
            node.tree = ProcessTree.for_platform().launch(argv, env=env, stdout=log, stderr=log)

    async def restart_coordinator(self) -> None:
        """The coordinator stops and starts again: a new directory, the same port. What the
        old one ordered is gone with it (as with a process that ends), the nodes' engines run
        on."""
        self.directory.close()
        for session in self.directory.nodes():
            self.directory.lose(session.node, "restart")
        await self.listener.stop()
        await self.directory.stop()
        self._coordinator()
        # The same manager (the gateway's pools) over the new directory.
        self.manager.agent.directory = self.directory
        self.directory.on_lost(self._lost)
        await self.listener.start()
        self.directory.start()

    async def stop(self) -> None:
        self.directory.close()
        orphans = [pid for s in self.directory.nodes() for pid in s.pids()]
        await self.manager.shutdown()
        await self.routes.aclose()  # no kept-alive data connection holds a node's proxy open
        for node in self.nodes.values():
            for proxy in (node.control, node.data):
                if proxy is not None:
                    proxy.heal()  # no link held in a hole keeps a node's listener open
            if node.tree is not None and node.tree.poll() is None:
                node.tree.terminate()
                if not await node.tree.exited(within=20):
                    node.tree.kill()
                await node.tree.gone(within=5)
            for proxy in (node.control, node.data):
                if proxy is not None:
                    await proxy.stop()
        ProcessTree.for_platform().end_orphans([*orphans, *filter(fake_engine, self.left)])
        await self.listener.stop()
        await self.directory.stop()
        self.print_logs()

    def print_logs(self, lines: int = 40) -> None:
        """The tail of every node's and engine's log, for a failed test's report."""
        for node in self.nodes.values():
            for log in sorted(node.home.logs_dir.glob("*.log")):
                tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
                print(f"--- {node.name}/{log.name}", *tail, sep="\n")

    # --- models and requests --------------------------------------------------------------------
    def model(self, model_id: str, mib: int = 16000, *, max_concurrency: int = 2,
              tokens: int = 8, delay: float = 0.0, max_replicas: int = 1) -> ReplicaPool:
        """A text model on the nodes' GPUs whose replicas are fake engines answering ``tokens``
        tokens, ``delay`` seconds apart."""
        served = ServedModel(id=model_id, kind="text", mode="gpu", required_mib=mib)
        engine = FakeEngine(tokens=tokens, delay=delay)
        env = EngineEnv(self.gateway.root, self.gateway.model_cache)

        def launch(port, device, offload):
            return engine.launch(served, device, env, port)

        pool = ReplicaPool(model_id, mib, launch_factory=launch,
                          max_concurrency=max_concurrency, max_replicas=max_replicas,
                          resend_unsent=True)
        pool.resend_pause_seconds = 0.05
        self.manager.register(ModelRef(model_id, Mode.GPU), "text", pool, "nvidia", "fake")
        return pool

    def _body(self, model_id: str, stream: bool = False, max_tokens: Optional[int] = None):
        return json.dumps({"model": model_id, "messages": [{"role": "user", "content": "hi"}],
                           "stream": stream,
                           **({"max_tokens": max_tokens} if max_tokens else {})}).encode()

    async def chat(self, model_id: str, max_tokens: Optional[int] = None) -> str:
        response, _replica = await to_model(
            self.manager, ModelRef(model_id, Mode.GPU), "POST", "/v1/chat/completions",
            self._body(model_id, max_tokens=max_tokens), {"content-type": "application/json"})
        assert response.status_code == 200, response.text
        return response.json()["choices"][0]["message"]["content"]

    async def stream(self, model_id: str, max_tokens: Optional[int] = None):
        """A streamed chat: ``(response, replica)``, its body still to read."""
        return await to_model(
            self.manager, ModelRef(model_id, Mode.GPU), "POST", "/v1/chat/completions",
            self._body(model_id, stream=True, max_tokens=max_tokens),
            {"content-type": "application/json"})
