"""``NodeRoutes``/``NodeTarget``: one client per node (no proxy from the environment, the CA's
verification), closed by ``aclose``; a target's URL and headers; three failed connections in a
row in one epoch lose the node once, an answer between starts the count again, and an older
epoch's failures count for nothing."""

from __future__ import annotations

import ssl

from omnia_infer.inference.agents.coordinator import AgentSession, NodeRoutes
from omnia_infer.inference.agents.messages import LoadOrder
from omnia_infer.inference.agents.protocol import REPLICA_HEADER, Registration
from tests.helpers import gpu


def _session(node="gpu-b", epoch=5, url="https://gpu-b.example:8724/"):
    return AgentSession(node, epoch, Registration(node, data_url=url), expires_at=0.0,
                        node=node, data_token="d4ta")


def _routes(verify=True):
    lost = []
    return NodeRoutes(verify=verify, on_unreachable=lambda node, _epoch: lost.append(node)), lost


async def test_one_client_per_node_without_the_environments_proxy(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.com:3128")
    routes, _lost = _routes()
    order = LoadOrder("m#1", gpu(0), generation=2)
    a, b = routes.target(_session(), order), routes.target(_session(), order)
    c = routes.target(_session("gpu-c"), order)
    assert a.client is b.client and a.client is not c.client
    assert a.client._trust_env is False
    await routes.aclose()
    assert a.client.is_closed and c.client.is_closed


def test_a_target_names_the_run_and_carries_the_token():
    routes, _lost = _routes()
    target = routes.target(_session(), LoadOrder("m#1", gpu(0), generation=2))
    assert target.url("/v1/chat/completions") == "https://gpu-b.example:8724/v1/chat/completions"
    assert target.headers() == {"Authorization": "Bearer d4ta", REPLICA_HEADER: "m#1/2"}


def test_the_ca_makes_the_verification(tmp_path):
    assert NodeRoutes.context("") is True
    import trustme

    ca = trustme.CA()
    ca.cert_pem.write_to_path(str(tmp_path / "ca.pem"))
    context = NodeRoutes.context(str(tmp_path / "ca.pem"))
    assert isinstance(context, ssl.SSLContext) and context.verify_mode is ssl.CERT_REQUIRED


async def test_three_failures_in_a_row_lose_the_node_once_and_close_its_client():
    routes, lost = _routes()
    target = routes.target(_session(), LoadOrder("m#1", gpu(0)))
    target.unreachable()
    target.unreachable()
    target.reached()
    target.unreachable()
    target.unreachable()
    assert lost == []
    for _ in range(4):
        target.unreachable()
    assert lost == ["gpu-b"]
    fresh = routes.target(_session(), LoadOrder("m#1", gpu(0)))
    assert fresh.client is not target.client
    await routes.aclose()
    assert target.client.is_closed and fresh.client.is_closed


async def test_a_new_epoch_counts_afresh_and_an_older_ones_failures_do_not_count():
    routes, lost = _routes()
    old = routes.target(_session(epoch=5), LoadOrder("m#1", gpu(0)))
    old.unreachable()
    old.unreachable()
    new = routes.target(_session(epoch=6), LoadOrder("m#1", gpu(0)))
    new.unreachable()
    old.unreachable()
    old.unreachable()
    assert lost == []
    new.unreachable()
    new.unreachable()
    assert lost == ["gpu-b"]
    await routes.aclose()



async def test_an_older_epochs_late_failures_never_close_a_newer_epochs_client():
    routes, lost = _routes()
    old = routes.target(_session(epoch=5), LoadOrder("m#1", gpu(0)))
    old.unreachable()
    old.unreachable()
    new = routes.target(_session(epoch=6), LoadOrder("m#2", gpu(0)))
    old.unreachable()  # the third, but of an epoch now gone
    assert lost == [] and not new.client.is_closed
    assert routes.target(_session(epoch=6), LoadOrder("m#3", gpu(0))).client is new.client
    await routes.aclose()
