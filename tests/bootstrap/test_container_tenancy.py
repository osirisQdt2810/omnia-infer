"""``Container`` and ``[tenants]``: without the table nothing of tenancy is built (no gate, no
fair pools, ``/metrics`` exactly 0.15's families and 1.1's calibrations); with it the ledger,
the gate and the tenant metrics are, every pool's rooms are fair, the usage books are read back
at start and written at shutdown, and the ledger's ``Lease`` is served only on the agents'
listener (``per-gpu``)."""

from __future__ import annotations

import logging

import pytest

from omnia_infer.bootstrap.commands.node.serve.command import ServeCommand
from omnia_infer.bootstrap.container import Container
from omnia_infer.core.contracts.quota.terms import QuotaPaths
from omnia_infer.core.errors import ConfigError
from omnia_infer.gateway.pipeline.stages.quota import Quota
from omnia_infer.gateway.quota.usage import Usage
from tests.bootstrap.test_container_agents import three_gpus  # noqa: F401 - fixture

#: 0.15's ``/metrics`` families on a desktop, in order: nothing of tenancy without the table.
FAMILIES_0_15 = [
    "omnia_infer_queue_wait_seconds", "omnia_infer_loads_total", "omnia_infer_load_seconds",
    "omnia_infer_placements_total", "omnia_infer_placement_wait_seconds",
    "omnia_infer_router_picks_total", "omnia_infer_router_prefix_chunks_total",
    "omnia_infer_router_saturated_total", "omnia_infer_build_info", "omnia_infer_requests_total",
    "omnia_infer_request_seconds", "omnia_infer_first_chunk_seconds",
    "omnia_infer_stream_seconds", "omnia_infer_refusals_total",
    "omnia_infer_requests_in_flight", "omnia_infer_requests_waiting", "omnia_infer_replicas",
]
#: And 1.1's, beside the gateway's own: which KV implementation runs (D43) and the speed
#: calibrations (D40).
FAMILIES_1_1 = [*FAMILIES_0_15[:9], "omnia_infer_kv_implementation_info", *FAMILIES_0_15[9:14],
                "omnia_infer_calibrations_total", *FAMILIES_0_15[14:]]


def _families(container: Container) -> list[str]:
    return [line.split()[2] for line in container.metrics.render().splitlines()
            if line.startswith("# TYPE")]


def _config(tmp_path, text: str) -> None:
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")


def _gates(container) -> list:
    """The gates its requests pass."""
    return [stage.gate for stage in container.pipeline.stages if isinstance(stage, Quota)]


def test_without_tenants_nothing_of_tenancy_is_built(tmp_path):
    container = Container(tmp_path)
    assert not container.tenancy
    assert container.quota_gate is None and container.quota_ledger is None
    assert _gates(container) == []
    assert not container.pool_factory.fair_queues
    assert _families(container) == FAMILIES_1_1


async def test_with_tenants_the_gate_fair_pools_and_metrics_are_built(tmp_path):
    _config(tmp_path, '[tenants]\nrequests_per_minute = 5\n')
    container = Container(tmp_path)
    assert container.tenancy and _gates(container) == [container.quota_gate]
    assert container.pool_factory.fair_queues
    families = _families(container)
    assert set(FAMILIES_0_15) <= set(families)
    assert {"omnia_infer_tenant_requests_total", "omnia_infer_tenant_tokens_total",
            "omnia_infer_tenant_requests_in_flight"} <= set(families)
    assert "omnia_infer_quota_leases_total" not in families  # local: no Lease served


async def test_the_books_are_read_back_and_written_at_shutdown(tmp_path):
    _config(tmp_path, '[tenants]\ntokens_per_day = 1000\n')
    container = Container(tmp_path)
    (await container.quota_gate.admit("app", "m")).end(Usage(300, 100))
    await container.start_books()
    await container.model_manager_shutdown()
    assert container.home.usage_file.exists()
    again = Container(tmp_path)
    assert again.quota_ledger.view("app")["tokens_left_today"] == 600
    await again.model_manager_shutdown()


def test_per_gpu_serves_the_lease_only_with_tenants(tmp_path, three_gpus):  # noqa: F811
    container = Container(tmp_path, agents="per-gpu")
    assert not container.agent_control.knows(QuotaPaths.LEASE)
    assert "omnia_infer_quota_leases_total" not in container.metrics.render()
    _config(tmp_path, "[tenants]\n")
    container = Container(tmp_path, agents="per-gpu")
    assert container.agent_control.knows(QuotaPaths.LEASE)
    assert "omnia_infer_quota_leases_total" in container.metrics.render()


def test_a_bad_tenants_table_stops_serve(tmp_path):
    _config(tmp_path, "[tenants]\nweight = -1\n")
    with pytest.raises(ConfigError, match=r"\[tenants\] weight"):
        Container(tmp_path)


def test_serve_warns_once_about_an_enforcing_saturation_detector(tmp_path, caplog):
    _config(tmp_path, '[tenants]\n\n[routing."m"]\nsaturation = "enforce"\n')
    with caplog.at_level(logging.WARNING):
        assert ServeCommand.warn_if_enforced(tmp_path / "config.toml")
    assert "tenant-blind" in caplog.text
    _config(tmp_path, '[tenants]\n\n[routing]\nsaturation = "shadow"\n')
    assert not ServeCommand.warn_if_enforced(tmp_path / "config.toml")
    _config(tmp_path, '[routing]\nsaturation = "nonsense"\n')
    assert not ServeCommand.warn_if_enforced(tmp_path / "config.toml")
