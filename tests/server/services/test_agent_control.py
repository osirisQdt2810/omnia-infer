"""``AgentControl``: the run's secret compared in constant time, a node token naming its node,
each body read as its v1 message and the reply written as proto3 JSON, and every refusal a
Connect error (400, 401, 403, 404)."""

from __future__ import annotations

import hmac
import json

import pytest

from omnia_infer.inference.agents.coordinator import AgentDirectory
from omnia_infer.inference.agents.protocol import AgentPaths
from omnia_infer.server.services.agent_control import (
    AgentControl,
    AgentDenied,
    NodeTokens,
    RunSecret,
)
from omnia_infer.server.services.tenancy.tokens import TokenStore

SECRET = "the-run-secret"
BEARER = f"Bearer {SECRET}"


def _control():
    return AgentControl(AgentDirectory(poll_seconds=0.01, epoch_start=1), RunSecret(SECRET))


def test_the_secret_is_compared_in_constant_time(monkeypatch):
    compared = []
    real = hmac.compare_digest

    def spy(a, b):
        compared.append((a, b))
        return real(a, b)

    monkeypatch.setattr(hmac, "compare_digest", spy)
    run = RunSecret(SECRET)
    assert run.identify(BEARER) == "" and run.identify(f"bearer {SECRET}") == ""
    assert run.identify("Bearer wrong") is None and run.identify(SECRET) is None
    assert run.identify("") is None
    assert (b"wrong", SECRET.encode()) in compared


def test_a_node_token_names_its_node(tmp_path):
    store = TokenStore(tmp_path / "node_tokens.json")
    token = store.issue("gpu-b")
    nodes = NodeTokens(store)
    assert nodes.identify(f"Bearer {token}") == "gpu-b"
    assert nodes.identify("Bearer wrong") is None and nodes.identify("") is None
    assert RunSecret(SECRET).identify(f"Bearer {token}") is None


async def test_a_node_is_registered_under_its_token_and_a_refusal_is_403(tmp_path):
    store = TokenStore(tmp_path / "node_tokens.json")
    bearer = f"Bearer {store.issue('gpu-b')}"
    directory = AgentDirectory(poll_seconds=0.01)
    control = AgentControl(directory, NodeTokens(store))
    body = {"agent_id": "gpu-b", "data_url": "https://gpu-b.example:8724"}
    lease = await control.call(AgentPaths.REGISTER, bearer, json.dumps(body).encode())
    assert lease["data_token"] and directory.session("gpu-b").node == "gpu-b"
    with pytest.raises(AgentDenied) as denied:
        await control.call(AgentPaths.REGISTER, bearer,
                           json.dumps({**body, "agent_id": "gpu-c"}).encode())
    assert (denied.value.status, denied.value.body()["code"]) == (403, "permission_denied")
    report = json.dumps({"agent_id": "gpu-b", "epoch": lease["epoch"]}).encode()
    assert await control.call(AgentPaths.REPORT, bearer, report) == {}
    run = AgentControl(directory, RunSecret(SECRET))
    assert await run.call(AgentPaths.REPORT, BEARER, report) == {"reregister": True}


async def test_a_register_report_commands_exchange():
    control = _control()
    lease = await control.call(AgentPaths.REGISTER, BEARER,
                               json.dumps({"agent_id": "cpu", "agentVersion": "0.13.0"}).encode())
    assert lease == {"epoch": 1, "lease_seconds": 5.0, "heartbeat_seconds": 1.0,
                     "poll_seconds": 0.01}
    assert await control.call(AgentPaths.REPORT, BEARER, b'{"agent_id": "cpu", "epoch": 1}') \
        == {}
    assert await control.call(AgentPaths.REPORT, BEARER, b'{"agent_id": "cpu", "epoch": 9}') \
        == {"reregister": True}
    assert await control.call(AgentPaths.POLL_COMMANDS, BEARER,
                              b'{"agent_id": "cpu", "epoch": 1}') == {}


@pytest.mark.parametrize("path, authorization, body, status, code", [
    ("/omnia.agent.v2.AgentControl/Register", BEARER, b"{}", 404, "not_found"),
    (AgentPaths.REGISTER, "Bearer wrong", b'{"agent_id": "cpu"}', 401, "unauthenticated"),
    (AgentPaths.REGISTER, "", b'{"agent_id": "cpu"}', 401, "unauthenticated"),
    (AgentPaths.REGISTER, BEARER, b"not json", 400, "invalid_argument"),
    (AgentPaths.REGISTER, BEARER, b'{"pid": -1, "agent_id": "cpu"}', 400, "invalid_argument"),
    (AgentPaths.REGISTER, BEARER, b"{}", 400, "invalid_argument"),
    (AgentPaths.REPORT, BEARER, b"[]", 400, "invalid_argument"),
])
async def test_each_refusal_is_a_connect_error(path, authorization, body, status, code):
    with pytest.raises(AgentDenied) as denied:
        await _control().call(path, authorization, body)
    assert (denied.value.status, denied.value.body()["code"]) == (status, code)
    assert denied.value.body()["message"]


def test_it_knows_exactly_the_v1_paths():
    control = _control()
    assert all(control.knows(p) for p in (AgentPaths.REGISTER, AgentPaths.REPORT,
                                           AgentPaths.POLL_COMMANDS))
    assert not control.knows("/agent/v1/register")


class TestWatch:
    """The route table's ``Watch`` on the run secret's listener, once given its source."""

    @staticmethod
    def _serving():
        from omnia_infer.inference.serving.routing.table.routes import (
            ModelRoutes,
            RouteTableSnapshot,
        )
        from omnia_infer.inference.serving.routing.table.source import RecordedRouteTableSource

        control = _control()
        control.serve_routes(RecordedRouteTableSource(
            [RouteTableSnapshot(9, 2, (ModelRoutes("m", "gpu"),))]))
        return control

    async def test_the_run_secret_reads_the_table(self):
        from omnia_infer.inference.serving.routing.table.routes import RoutePaths

        reply = await self._serving().call(RoutePaths.WATCH, BEARER,
                                           b'{"known_epoch": 9, "wait_seconds": 1}')
        assert reply == {"epoch": 9, "version": 2,
                         "models": [{"model": "m", "mode": "MODE_GPU"}]}

    async def test_a_node_credential_is_refused(self):
        with pytest.raises(AgentDenied) as refused:
            await self._serving().watch(b"{}", node="gpu-b")
        assert refused.value.status == 403

    @pytest.mark.parametrize("body", [b"[]", b'{"wait_seconds": "NaN"}', b"not json"])
    async def test_a_malformed_body_is_400(self, body):
        from omnia_infer.inference.serving.routing.table.routes import RoutePaths

        with pytest.raises(AgentDenied) as refused:
            await self._serving().call(RoutePaths.WATCH, BEARER, body)
        assert refused.value.status == 400

    async def test_without_a_source_it_is_not_a_path(self):
        from omnia_infer.inference.serving.routing.table.routes import RoutePaths

        control = _control()
        assert not control.knows(RoutePaths.WATCH)
        with pytest.raises(AgentDenied) as refused:
            await control.call(RoutePaths.WATCH, BEARER, b"{}")
        assert refused.value.status == 404


class TestLease:
    """The quota ledger's ``Lease`` on the run secret's listener (tenancy), leased in chunks."""

    @staticmethod
    def _serving():
        from omnia_infer.core.home.tenants import TenancySettings, TenantPolicy
        from omnia_infer.inference.serving.ledger import QuotaLedger

        control = _control()
        control.serve_quota(QuotaLedger(TenancySettings(TenantPolicy(requests_per_minute=100)),
                                        epoch=7))
        return control

    async def test_the_run_secret_leases_a_chunk(self):
        from omnia_infer.inference.serving.quota.terms import QuotaPaths

        body = json.dumps({"gateway_id": "gw", "gateway_epoch": 1,
                           "tenants": [{"tenant": "a", "want_requests": 1}]}).encode()
        reply = await self._serving().call(QuotaPaths.LEASE, BEARER, body)
        assert reply["ledger_epoch"] == 7 and reply["grants"][0]["requests"] == 5
        assert reply["grants"][0]["terms"]["limited"] == ["LIMIT_REQUESTS_PER_MINUTE"]

    async def test_a_node_credential_is_refused(self):
        with pytest.raises(AgentDenied) as refused:
            await self._serving().lease(b"{}", node="gpu-b")
        assert refused.value.status == 403

    @pytest.mark.parametrize("body", [b"[]", b'{"gateway_epoch": -1}', b"not json"])
    async def test_a_malformed_body_is_400(self, body):
        from omnia_infer.inference.serving.quota.terms import QuotaPaths

        with pytest.raises(AgentDenied) as refused:
            await self._serving().call(QuotaPaths.LEASE, BEARER, body)
        assert refused.value.status == 400

    async def test_without_a_ledger_it_is_not_a_path(self):
        from omnia_infer.inference.serving.quota.terms import QuotaPaths

        control = _control()
        assert not control.knows(QuotaPaths.LEASE)
        with pytest.raises(AgentDenied) as refused:
            await control.call(QuotaPaths.LEASE, BEARER, b"{}")
        assert refused.value.status == 404


class TestPublishKv:
    """The agents' KV events (0.17, D25), on both listeners: a live epoch's batch goes to the
    feed with the caller's node; a stale one answers ``reregister``."""

    class Feed:
        def __init__(self):
            self.got = []

        async def publish(self, batch, *, node=""):
            from omnia_infer.inference.engines.kv.events import KvAck

            self.got.append((batch.agent_id, node, [r.key for r in batch.replicas]))
            return KvAck()

    async def _registered(self, control, bearer, agent_id="cpu", **more):
        lease = await control.call(AgentPaths.REGISTER, bearer,
                                   json.dumps({"agent_id": agent_id, **more}).encode())
        return lease["epoch"]

    async def test_a_live_epochs_batch_reaches_the_feed(self):
        from omnia_infer.inference.engines.kv.events import KvPaths

        control, feed = _control(), self.Feed()
        control.serve_kv(feed)
        epoch = await self._registered(control, BEARER)
        body = json.dumps({"agent_id": "cpu", "epoch": epoch, "replicas": [
            {"replica_id": "m#1", "generation": 2, "reset": True}]}).encode()
        assert await control.call(KvPaths.PUBLISH, BEARER, body) == {}
        stale = json.dumps({"agent_id": "cpu", "epoch": epoch + 5}).encode()
        assert await control.call(KvPaths.PUBLISH, BEARER, stale) == {"reregister": True}
        assert feed.got == [("cpu", "", ["m#1/2"])]

    async def test_a_node_token_publishes_for_its_own_node(self, tmp_path):
        from omnia_infer.inference.engines.kv.events import KvPaths

        store = TokenStore(tmp_path / "node_tokens.json")
        bearer = f"Bearer {store.issue('gpu-b')}"
        control, feed = AgentControl(AgentDirectory(poll_seconds=0.01),
                                     NodeTokens(store)), self.Feed()
        control.serve_kv(feed)
        epoch = await self._registered(control, bearer, "gpu-b",
                                       data_url="https://gpu-b.example:8724")
        body = json.dumps({"agent_id": "gpu-b", "epoch": epoch}).encode()
        assert await control.call(KvPaths.PUBLISH, bearer, body) == {}
        assert feed.got == [("gpu-b", "gpu-b", [])]
        with pytest.raises(AgentDenied) as refused:
            await control.call(KvPaths.PUBLISH, BEARER, body)
        assert refused.value.status == 401

    @pytest.mark.parametrize("body", [b"[]", b'{"epoch": -1}', b"not json",
                                      b'{"agent_id": "' + b"x" * (1 << 21) + b'"}'],
                             ids=["list", "negative", "not_json", "too_large"])
    async def test_a_malformed_or_oversized_body_is_400(self, body):
        from omnia_infer.inference.engines.kv.events import KvPaths

        control = _control()
        control.serve_kv(self.Feed())
        with pytest.raises(AgentDenied) as refused:
            await control.call(KvPaths.PUBLISH, BEARER, body)
        assert refused.value.status == 400

    async def test_without_a_feed_it_is_not_a_path(self):
        from omnia_infer.inference.engines.kv.events import KvPaths

        assert not _control().knows(KvPaths.PUBLISH)
