"""Upgrading a cluster's nodes one at a time (1.0, D37), on one box: two real node agent
processes over TLS, a model under continuous load. Each node in turn is told to stop
(``SIGTERM``; a new process started once it exits, as a service manager restarts an upgraded
node): it drains, its replica retires, one starts on the other node, the old one is unloaded
once idle, and the agent exits 0. No request fails."""

from __future__ import annotations

import asyncio
import os
import sys

import pytest

from tests.fakes.nodes import NodeCluster

LEASE = 1.0
WAIT = 120.0

pytestmark = [
    pytest.mark.skipif(sys.platform == "darwin" and os.environ.get("CI") == "true",
                       reason="CI's macOS time budget (as the other node clusters)"),
    pytest.mark.timeout(int(4 * WAIT + 60)),
]


async def test_a_rolling_upgrade_of_both_nodes_fails_no_request(tmp_path):
    cluster = NodeCluster(tmp_path, {"node-a": ("x",), "node-b": ("x",)}, lease=LEASE,
                          drain_seconds=WAIT)
    try:
        await cluster.start()
        pool = cluster.model("x", tokens=2, delay=0.01)
        cluster.manager.start_retiring()
        await cluster.chat("x")
        done: list[str] = []
        failed: list[BaseException] = []
        stop = asyncio.Event()

        async def client() -> None:
            while not stop.is_set():
                try:
                    done.append(await cluster.chat("x"))
                except Exception as exc:  # noqa: BLE001 - every failure is the finding
                    failed.append(exc)

        clients = [asyncio.ensure_future(client()) for _ in range(4)]
        first = next(w for w in pool.workers if w.running).device.node
        order = [first, "node-b" if first == "node-a" else "node-a"]
        for name in order:
            node = cluster.nodes[name]
            epoch = cluster.directory.session(name).epoch
            served = len(done)
            node.tree.terminate()  # its service stops it: it drains, then exits 0
            assert await node.tree.exited(within=WAIT)
            assert node.tree.poll() == 0
            await node.tree.gone(within=5)
            assert all(w.device.node != name for w in pool.workers if w.running)
            cluster.spawn(name)  # upgraded and started again
            await cluster.registered(name, after=epoch)
            await asyncio.wait_for(_until(lambda n=served: len(done) > n + 8), WAIT)
        stop.set()
        await asyncio.gather(*clients)
        assert failed == [] and len(done) > 16
    finally:
        await cluster.stop()


async def _until(condition) -> None:
    while not condition():
        await asyncio.sleep(0.02)
