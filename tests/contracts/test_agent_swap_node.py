"""The agent side of ``omnia.agent.v1`` as another machine's agent (a node), run against an agent
EXECUTABLE (D16's swap test, node leg): over TLS to a coordinator in this process, with a node
token; ``--data-listen`` on loopback, its proxy advertised at the address it bound. The agent is
whatever ``OMNIA_INFER_AGENT_COMMAND`` names, else omnia-infer's own; its engines are
``omnia-infer fake-engine`` processes and its devices come from ``--fake-devices``.

PROCESS.md's node rules: its registration says where its proxy is and what it runs on; the proxy
takes only the epoch's data token, forwards to the run's engine, and says ``X-Omnia-Unsent`` for
a run it does not hold; a launch's ``${OMNIA_HOME}``/``${OMNIA_MODELS}`` are its own folders;
cut off for three leases it unloads everything and keeps registering, never exiting; a revoked
token is exit 2.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

import omnia_infer
from omnia_infer.bootstrap.commands.node.agent.command import AgentCommand
from omnia_infer.bootstrap.listener import SideListener
from omnia_infer.coordinator.agents import (
    AgentDirectory,
    AgentSpec,
    NodeRoutes,
    NodeTerms,
)
from omnia_infer.coordinator.agents.listener.app import AgentApp
from omnia_infer.coordinator.agents.listener.control import AgentControl, NodeTokens
from omnia_infer.core.contracts.agent.messages import LoadOrder
from omnia_infer.core.contracts.agent.protocol import (
    AGENT_WIRE,
    REPLICA_HEADER,
    SECRET_ENV,
    UNSENT_HEADER,
)
from omnia_infer.core.contracts.engine.launch import HostPaths, WorkerLaunch
from omnia_infer.core.home import HomeLayout
from omnia_infer.core.home.tokens import TokenStore
from omnia_infer.core.process.base import ProcessTree
from omnia_infer.core.process.loopback_port import LoopbackPort
from tests.fakes.nodes import Certificates
from tests.helpers import free_port, gpu, until

LEASE = 1.0
START = 60.0
NODE = "gpu-b"


class Coordinator:
    """A coordinator's nodes' side, in this process: a directory, the TLS listener, the routes."""

    def __init__(self, folder: Path) -> None:
        from omnia_infer.core.devices import MachineProbe
        from omnia_infer.core.devices import probes as _probes  # noqa: F401 - as Container does
        from omnia_infer.core.devices.compatibility.environment import Environment

        self.certs = Certificates(folder / "certs")
        self.home = HomeLayout(folder / "gateway")
        self.tokens = TokenStore(self.home.node_tokens_file)
        self.token = self.tokens.issue(NODE)
        self.port = free_port()
        platform = Environment.from_report(MachineProbe().report()).platform.family
        self.routes = NodeRoutes(verify=NodeRoutes.context(self.certs.ca),
                                 on_unreachable=lambda _node, _epoch: None)
        self.directory = AgentDirectory(
            node_lease_seconds=LEASE, poll_seconds=0.3, routes=self.routes,
            terms=NodeTerms(NodeTerms.minor(omnia_infer.__version__), platform),
            paths=HostPaths(str(self.home.root), str(self.home.model_cache)))
        self.listener = self._listener()

    def _listener(self) -> SideListener:
        control = AgentControl(self.directory, NodeTokens(self.tokens))
        return SideListener(AgentApp(control).build(), host="127.0.0.1", port=self.port,
                            certfile=self.certs.cert, keyfile=self.certs.cert)

    async def start(self) -> None:
        await self.listener.start()
        self.directory.start()

    async def stop(self) -> None:
        self.directory.close()
        await self.listener.stop()
        await self.routes.aclose()
        await self.directory.stop()


@pytest.fixture
async def coordinator(tmp_path):
    made = Coordinator(tmp_path)
    await made.start()
    yield made
    await made.stop()


def _agent(tmp_path: Path, coordinator: Coordinator, secret: str) -> ProcessTree:
    """The agent executable under test, started as PROCESS.md says for a node."""
    home = tmp_path / "node"
    listed = tmp_path / "devices.json"
    listed.write_text(json.dumps([AGENT_WIRE.encode(gpu(0, total=24000))]))
    certs = coordinator.certs
    argv = [*AgentCommand.command_line(AgentSpec(NODE, "nvidia"),
                                       f"https://127.0.0.1:{coordinator.port}", home=home),
            "--fake-devices", str(listed), "--data-listen", "127.0.0.1:0",
            "--tls-cert", certs.cert, "--tls-key", certs.cert, "--ca", certs.ca]
    env = {**os.environ, SECRET_ENV: secret}
    home.mkdir(parents=True, exist_ok=True)
    with open(tmp_path / "agent.log", "ab") as log:
        return ProcessTree.for_platform().launch(argv, env=env, stdout=log, stderr=log)


def _place(coordinator: Coordinator, session, port: int):
    """A place of ``m#1`` on a fake engine whose model is named by a path in this host's home."""
    device = session.devices("nvidia")[0].device
    order = LoadOrder("m#1", device, model="m", generation=1, port=port)
    argv = (sys.executable, "-m", "omnia_infer", "fake-engine", "--port", str(port),
            "--model", f"{coordinator.home.model_cache}{os.sep}m")
    launch = WorkerLaunch(argv=argv, health_path="/health", ready_timeout_seconds=60.0,
                          device_mib=1000)
    return order, session.start(order, launch)


async def test_a_node_agent_keeps_the_protocol(coordinator, tmp_path):
    tree = _agent(tmp_path, coordinator, coordinator.token)
    try:
        directory = coordinator.directory
        await until(lambda: directory.session(NODE) is not None, timeout=START)
        session = directory.session(NODE)
        registration = session.registration

        # Its registration says where its proxy is (the address it bound, on loopback) and
        # what it runs on; its devices are stamped with its node.
        assert registration.data_url.startswith("https://127.0.0.1:")
        assert registration.platform == coordinator.directory.terms.platform
        assert [d.device.id for d in session.devices("nvidia")] == [f"{NODE}/nvidia:0"]

        # A place: run with this node's own folders in place of this host's.
        port = free_port()
        order, run = _place(coordinator, session, port)
        await asyncio.wait_for(run.ready(), START)
        target = run.target
        response = await target.client.get(target.url("/v1/models"),
                                           headers=dict(target.headers()))
        node_models = HomeLayout(tmp_path / "node").model_cache
        assert response.status_code == 200
        assert response.json()["data"][0]["id"] == f"{node_models}{os.sep}m"

        # Its proxy takes only this epoch's data token, and says unsent for a run it lacks.
        wrong = {**target.headers(), "Authorization": "Bearer not-the-token"}
        assert (await target.client.get(target.url("/v1/models"),
                                        headers=wrong)).status_code == 401
        other = {**target.headers(), REPLICA_HEADER: "x#9/1"}
        refused = await target.client.get(target.url("/v1/models"), headers=other)
        assert refused.status_code == 503 and refused.headers[UNSENT_HEADER] == "1"

        # Cut off for three leases: it unloads everything and keeps registering.
        await coordinator.listener.stop()
        await until(lambda: LoopbackPort(port).is_free(), timeout=3 * LEASE + 30)
        await asyncio.sleep(1.0)
        assert tree.poll() is None, "a node agent never exits for a lost coordinator"
        coordinator.listener = coordinator._listener()
        await coordinator.listener.start()
        await until(lambda: directory.session(NODE).epoch > session.epoch
                    and not directory.session(NODE).lost, timeout=START)
    finally:
        tree.kill()
        await tree.gone(within=10)


async def test_a_revoked_token_is_exit_2(coordinator, tmp_path):
    tree = _agent(tmp_path, coordinator, coordinator.token)
    try:
        await until(lambda: coordinator.directory.session(NODE) is not None, timeout=START)
        assert coordinator.tokens.revoke(NODE)
        assert await tree.exited(within=START) and tree.poll() == 2
    finally:
        tree.kill()


async def test_a_node_without_its_token_is_exit_2(coordinator, tmp_path):
    tree = _agent(tmp_path, coordinator, "not-a-node-token")
    assert await tree.exited(within=START) and tree.poll() == 2

