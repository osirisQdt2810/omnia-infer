"""``Container`` with gateway workers (``workers`` above 1, 0.18): the supervisor's side is
built (the control listener's route table and leases without agent processes, the broker, the
channel), and ``/metrics`` sums the workers' registries in; with 1 none of it exists."""

from __future__ import annotations

from omnia_infer.core.telemetry.merge import MetricFamilies, MetricFamily, MetricSample
from omnia_infer.inference.serving.routing.table.routes import RoutePaths
from omnia_infer.server.bootstrap.container import Container
from tests.fakes.identity import TENANTS_TOML


async def test_one_worker_builds_nothing_of_it(tmp_path):
    container = Container(tmp_path)
    assert container.gateway_channel is None and container.agent_control is None
    assert container.run_secret == "" and container.gateway_workers == 1
    assert await container.render_metrics() == container.metrics.render()


def test_workers_get_a_control_listener_of_their_own(tmp_path):
    (tmp_path / "config.toml").write_text(TENANTS_TOML, encoding="utf-8")
    container = Container(tmp_path, workers=3)
    assert container.gateway_channel is not None and container.run_secret
    control = container.agent_control
    assert control.knows(RoutePaths.WATCH) and control.knows("/omnia.quota.v1.Quota/Lease")
    assert not control.knows("/omnia.agent.v1.AgentControl/Register")
    text = container.metrics.render()
    assert "omnia_infer_gateway_workers" in text and "omnia_infer_route_table_version" in text


def test_the_welcome_says_where_to_read_and_relay(tmp_path):
    container = Container(tmp_path, workers=2)
    container.agents_url, container.admin_url = "http://127.0.0.1:1", "http://127.0.0.1:2"
    container.listen_share = lambda pid: f"share-{pid}"
    welcome = container._welcome(77)
    assert (welcome.control_url, welcome.admin_url, welcome.listen_share) == (
        "http://127.0.0.1:1", "http://127.0.0.1:2", "share-77")
    assert welcome.epoch == container.model_manager.routes.epoch and not welcome.tenancy


async def test_metrics_sum_every_workers_registry_in(tmp_path, monkeypatch):
    container = Container(tmp_path, workers=2)
    family = MetricFamily("omnia_infer_gateway_admit_seconds_count", "n", "counter",
                          (MetricSample("omnia_infer_gateway_admit_seconds_count", (), 3.0),))

    async def families():
        return [MetricFamilies((family,)), MetricFamilies((family,))]

    monkeypatch.setattr(container.gateway_channel, "families", families)
    assert "omnia_infer_gateway_admit_seconds_count 6.0" in await container.render_metrics()


def test_a_forgotten_worker_drops_its_quota_holdings(tmp_path):
    (tmp_path / "config.toml").write_text(TENANTS_TOML, encoding="utf-8")
    container = Container(tmp_path, workers=2)
    forgotten = []
    container.quota_ledger.forget = forgotten.append
    container.gateway_channel.on_forget("gw-1")
    assert forgotten == ["gw-1"]
