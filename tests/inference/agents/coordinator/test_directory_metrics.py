"""``AgentMetrics``: the agent families render only once built (a desktop's ``/metrics`` never
shows them), count each loss by agent and reason, and keep the ``agent`` label bounded."""

from __future__ import annotations

from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.inference.agents.coordinator import AgentDirectory, AgentMetrics
from omnia_infer.inference.agents.protocol import Registration


def test_nothing_renders_until_it_is_built():
    registry = MetricRegistry()
    AgentDirectory()
    assert "omnia_infer_agent" not in registry.render()


def test_the_states_and_the_losses_render():
    registry = MetricRegistry()
    directory = AgentDirectory()
    metrics = AgentMetrics(registry, directory.counts, agents=("nvidia-0", "cpu"))
    directory.metrics = metrics
    directory.register(Registration("nvidia-0"))
    directory.register(Registration("cpu"))
    directory.lose("nvidia-0", "exited")
    directory.fence("nvidia-0")
    text = registry.render()
    assert 'omnia_infer_agents{state="live"} 1.0' in text
    assert 'omnia_infer_agents{state="lost"} 1.0' in text
    assert 'omnia_infer_agent_losses_total{agent="nvidia-0",reason="exited"} 1.0' in text
    assert 'omnia_infer_agent_losses_total{agent="nvidia-0",reason="fenced"} 1.0' in text


def test_an_agent_ending_at_shutdown_is_not_counted():
    registry = MetricRegistry()
    directory = AgentDirectory()
    directory.metrics = AgentMetrics(registry, directory.counts, agents=("cpu",))
    directory.register(Registration("cpu"))
    directory.close()
    directory.lose("cpu", "exited")
    assert "omnia_infer_agent_losses_total{" not in registry.render()


def test_the_agent_label_is_bounded():
    registry = MetricRegistry()
    metrics = AgentMetrics(registry, lambda: (0, 0), agents=("cpu",))
    for n in range(50):
        metrics.lost(f"stranger-{n}", "lease")
    text = registry.render()
    assert 'agent="other",reason="lease"} 50.0' in text and "stranger" not in text
