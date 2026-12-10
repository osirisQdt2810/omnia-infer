"""``Container`` with ``[nodes]``: refused with ``--agents local``, required by ``none``; ``none``
builds a ``RemoteAgent`` and no fleet, the node metrics and the nodes' listener; a node joins
over that listener with its token, its holdings count as installed, and the shutdown closes
it all; without ``[nodes]`` ``/metrics`` has no node family."""

from __future__ import annotations

import httpx
import pytest

import omnia_infer
from omnia_infer.core.errors import ConfigError
from omnia_infer.inference.agents.coordinator import NodeTerms, RemoteAgent
from omnia_infer.inference.agents.protocol import (
    AGENT_WIRE,
    AgentPaths,
    Installed,
    InstalledEngine,
    Registration,
    Snapshot,
)
from omnia_infer.server.bootstrap.container import Container
from tests.helpers import free_port
from tests.server.bootstrap.test_container_agents import three_gpus  # noqa: F401 - a fixture


def _nodes(tmp_path, port=None, extra=""):
    port = port or free_port()
    (tmp_path / "config.toml").write_text(f'[nodes]\nlisten = "127.0.0.1:{port}"\n{extra}')
    return port


def test_a_home_with_nodes_still_serves_every_local_command(tmp_path):
    _nodes(tmp_path)
    container = Container(tmp_path)
    assert container.node_settings is None and container.node_listener is None


def test_serve_refuses_nodes_with_local_agents(tmp_path, capsys):
    from omnia_infer.cli import CommandLine

    _nodes(tmp_path)
    assert CommandLine().run(["serve", "--home", str(tmp_path)]) == 1
    assert "need --agents per-gpu or none" in capsys.readouterr().err
    assert CommandLine().run(["models", "list", "--home", str(tmp_path)]) == 0


def test_none_without_nodes_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match=r"\[nodes\] listen"):
        Container(tmp_path, agents="none")


def test_none_builds_the_nodes_side_and_no_fleet(tmp_path):
    _nodes(tmp_path, extra='slices = ["nvidia"]\nlease_seconds = 3\n')
    container = Container(tmp_path, agents="none")
    agent = container.model_manager.agent
    assert isinstance(agent, RemoteAgent) and agent.slices() == ("nvidia",)
    assert container.agent_fleet is None and container.agent_control is None
    assert container.node_listener is not None and container.worker_pool_factory.resend_unsent
    directory = container.agent_directory
    assert directory.node_lease_seconds == 3.0 and directory.paths.home == str(tmp_path)
    assert directory.terms == NodeTerms(NodeTerms.minor(omnia_infer.__version__),
                                        container.environment.platform.family, ("nvidia",))
    assert container.installed_models.cluster is agent


def test_without_nodes_there_is_no_node_family(tmp_path, three_gpus):  # noqa: F811
    container = Container(tmp_path, agents="per-gpu")
    assert container.node_listener is None and container.installed_models.cluster is None
    assert "omnia_infer_node_" not in container.metrics.render()


async def test_a_node_joins_over_its_listener_and_the_shutdown_closes_it(tmp_path):
    port = _nodes(tmp_path)
    container = Container(tmp_path, agents="none")
    token = container.node_tokens.issue("gpu-b")
    held = Installed((InstalledEngine("llamacpp", ("cpu",)),), ("qwen3-1.7b-q4_k_m",))
    registration = Registration("gpu-b", omnia_infer.__version__, 1, Snapshot(installed=held),
                                "http://127.0.0.1:9", container.environment.platform.family)
    await container.start_agents()
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            refused = await client.post(AgentPaths.REGISTER, content=AGENT_WIRE.dumps(
                registration), headers={"Authorization": "Bearer wrong"})
            lease = await client.post(AgentPaths.REGISTER, content=AGENT_WIRE.dumps(
                registration), headers={"Authorization": f"Bearer {token}"})
        assert refused.status_code == 401
        assert lease.status_code == 200 and lease.json()["data_token"]
        assert container.model_manager.agent.holds("llamacpp", "cpu", "qwen3-1.7b-q4_k_m")
        assert not container._held_here("llamacpp", "cpu", "qwen3-1.7b-q4_k_m")
        assert container._held_here("vllm", "gpu", "a-hand-model")
        container.installed_models._hand["qwen3-1.7b-q4_k_m"] = ("text", None)  # shadows it
        assert container._held_here("llamacpp", "cpu", "qwen3-1.7b-q4_k_m")
        text = container.metrics.render()
        assert 'omnia_infer_node_up{node="gpu-b"} 1.0' in text
        assert [n["node"] for n in container.node_service.nodes()] == ["gpu-b"]
    finally:
        await container.model_manager_shutdown()
    async with httpx.AsyncClient() as client:
        with pytest.raises(httpx.ConnectError):
            await client.get(f"http://127.0.0.1:{port}/")


def test_nodes_need_a_weights_folder_apart_from_the_home(tmp_path):
    _nodes(tmp_path)
    with pytest.raises(ConfigError, match="weights folder apart from the home"):
        Container(tmp_path, agents="none", models_dir=tmp_path)
