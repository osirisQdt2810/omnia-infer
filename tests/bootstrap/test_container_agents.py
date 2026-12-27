"""``Container(agents=...)``: ``per-gpu`` builds the agent processes' side (a ``RemoteAgent``
coordinated, a fleet planned over the GPUs ``--gpus`` names, the agent metrics, every pool
resending, an agent's loss reviving its replicas); ``local``, the default, builds none of it,
and ``--gpus`` names only GPUs this machine has."""

from __future__ import annotations

import dataclasses

import pytest

from omnia_infer.agent.local.in_process import LocalAgent
from omnia_infer.bootstrap.container import Container
from omnia_infer.coordinator.agents import AgentSpec, RemoteAgent
from omnia_infer.core.contracts.agent.protocol import Registration
from omnia_infer.core.devices import DEVICE_PROBES
from omnia_infer.core.devices.compatibility.environment import Environment
from omnia_infer.core.errors import ConfigError
from tests.helpers import fake_probe, gpu


@pytest.fixture
def three_gpus(monkeypatch):
    """This machine has three NVIDIA GPUs, whatever it really has."""
    probe = fake_probe([gpu(0), gpu(1), gpu(2)])
    real, really = DEVICE_PROBES.get, Environment.from_report

    def with_cuda(*args, **kwargs):
        here = really(*args, **kwargs)
        return dataclasses.replace(here, platform=dataclasses.replace(here.platform,
                                                                      accelerator="cuda"))

    monkeypatch.setattr(Environment, "from_report", with_cuda)
    monkeypatch.setattr(DEVICE_PROBES, "get",
                        lambda name: (lambda: probe) if name == "nvidia" else real(name))
    return probe


def test_per_gpu_builds_the_agent_side(tmp_path, three_gpus):
    container = Container(tmp_path, agents="per-gpu", gpus=(0, 2))
    assert isinstance(container.model_manager.agent, RemoteAgent)
    assert container.model_manager.agent.slices() == ("cpu", "nvidia")
    assert container.agent_fleet.specs == (AgentSpec("nvidia-0", "nvidia", (0,)),
                                           AgentSpec("nvidia-2", "nvidia", (2,)),
                                           AgentSpec("cpu", "cpu"))
    assert three_gpus.indices == frozenset({0, 2})
    assert container.worker_pool_factory.resend_unsent
    text = container.metrics.render()
    assert 'omnia_infer_agents{state="live"} 0.0' in text
    assert "omnia_infer_agent_losses_total" in text


def test_an_agent_lost_revives_its_replicas(tmp_path, three_gpus, monkeypatch):
    container = Container(tmp_path, agents="per-gpu")
    revived = []
    monkeypatch.setattr(container.model_manager, "revive", lambda: revived.append(1) or 0)
    container.agent_directory.register(Registration("nvidia-1"))
    container.agent_directory.lose("nvidia-1", "exited")
    assert revived == [1]


def test_local_builds_none_of_it(tmp_path):
    container = Container(tmp_path)
    assert isinstance(container.model_manager.agent, LocalAgent)
    assert (container.agents, container.agent_fleet, container.agent_directory,
            container.agent_control) == ("local", None, None, None)
    assert not container.worker_pool_factory.resend_unsent
    assert "omnia_infer_agent" not in container.metrics.render()
    assert container.metrics.render() == Container(tmp_path, agents="local").metrics.render()


async def test_starting_and_stopping_agents_in_one_process_does_nothing(tmp_path):
    container = Container(tmp_path)
    await container.start_agents()
    await container.model_manager_shutdown()


def test_gpus_names_only_gpus_this_machine_has(tmp_path, three_gpus):
    with pytest.raises(ConfigError, match="--gpus 5: no such GPU here"):
        Container(tmp_path, gpus=(0, 5))
    assert Container(tmp_path, gpus=(1,)).model_manager.probes["nvidia"].indices == {1}


def test_an_unknown_layout_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="--agents"):
        Container(tmp_path, agents="everywhere")


def test_per_gpu_serves_the_route_table_and_counts_its_watches(tmp_path, three_gpus):
    from omnia_infer.core.contracts.routing.routes import RoutePaths

    container = Container(tmp_path, agents="per-gpu")
    assert container.agent_control.knows(RoutePaths.WATCH)
    assert "omnia_infer_route_table_watchers" in container.metrics.render()


def test_local_serves_no_route_table_and_its_metrics_are_unchanged(tmp_path):
    container = Container(tmp_path)
    assert container.agent_control is None
    assert "route_table" not in container.metrics.render()


async def test_shutdown_answers_a_pending_watch_first(tmp_path):
    import asyncio

    container = Container(tmp_path)
    routes = container.model_manager.routes
    known = routes.current()
    waiting = asyncio.ensure_future(routes.watch(known.epoch, known.version, 30.0))
    await asyncio.sleep(0.01)
    order = []
    real_close = routes.close
    routes.close = lambda: (order.append("routes"), real_close())
    real_shutdown = container.model_manager.shutdown

    async def shutdown(*args):
        order.append("models")
        await real_shutdown(*args)

    container.model_manager.shutdown = shutdown
    await container.model_manager_shutdown()
    assert order == ["routes", "models"]
    assert await asyncio.wait_for(waiting, 0.5) is known
