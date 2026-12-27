"""The route table's swap test (D16, D20): a reader in another process, started through
``OMNIA_INFER_ROUTE_READER_COMMAND`` (a JSON argv prefix; ``python -m
tests.fakes.route_reader`` by default, ``--url U`` appended, the secret in
``OMNIA_INFER_ROUTE_SECRET``), reads the coordinator's table by ``Watch`` on its control
listener and must choose exactly as the gateway does in process; see a change within the
staleness bound; adopt a restarted coordinator's new epoch although its version is lower; exit 2
on a wrong secret; and ignore fields it does not know (every reply here carries some)."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import random
import sys
import time

import pytest

from omnia_infer.bootstrap.listener import SideListener
from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.agents import AgentDirectory
from omnia_infer.coordinator.agents.listener.app import AgentApp
from omnia_infer.coordinator.agents.listener.control import AgentControl, RunSecret
from omnia_infer.coordinator.publisher import RoutePublisher
from omnia_infer.core.contracts.admission.refusals import Saturated
from omnia_infer.core.contracts.routing.routes import (
    AdmissionLimits,
    ModelRoutes,
    RouteProfile,
    RouteReplica,
    RouteState,
)
from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.router import ReplicaCount, RouteChooser

READER_COMMAND_ENV = "OMNIA_INFER_ROUTE_READER_COMMAND"
SECRET_ENV = "OMNIA_INFER_ROUTE_SECRET"
SECRET = "the-run-secret"
REF = ModelRef("m", Mode.GPU)
#: The staleness bound: a tick, a heartbeat (none here: the row is set at once) and the trip.
STALENESS = 1.5
PROMPTS = ["", "a" * 1100, "a" * 600 + "b" * 900, "c" * 2100]


class FakePool:
    """What the publisher reads of a pool: a row the test sets."""

    def __init__(self, row: ModelRoutes) -> None:
        self.row = row

    def model_routes(self, ref, kind="", engine="", *, loads=None) -> ModelRoutes:
        return self.row


@dataclasses.dataclass
class Entry:
    ref: ModelRef
    pool: FakePool
    kind: str = "text"
    engine_name: str = "vllm"


class NewerControl(AgentControl):
    """Every ``Watch`` reply carries fields a newer coordinator might write."""

    async def watch(self, body: bytes, node: str = "") -> dict:
        reply = await super().watch(body, node)
        reply["region"] = "rack-2"
        for model in reply.get("models", []):
            model["future"] = {"x": 1}
            for replica in model.get("replicas", []):
                replica["data_token"] = "t"
        return reply


def _row(n: int = 3) -> ModelRoutes:
    return ModelRoutes("m", "gpu", "text", "vllm", 3, RouteProfile.of(RoutingSettings()),
                       AdmissionLimits(4, 8, 30.0, 300.0),
                       replicas=tuple(RouteReplica(f"r{i}/1", RouteState.READY)
                                      for i in range(n)))


class Reader:
    """One reader process and its JSON lines."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self.process = process

    @classmethod
    async def start(cls, url: str, secret: str = SECRET) -> Reader:
        prefix = json.loads(os.environ.get(READER_COMMAND_ENV, "null")) or [
            sys.executable, "-m", "tests.fakes.route_reader"]
        process = await asyncio.create_subprocess_exec(
            *prefix, "--url", url, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, env={**os.environ, SECRET_ENV: secret})
        return cls(process)

    async def ask(self, line: dict, timeout: float = 10.0) -> dict:
        self.process.stdin.write((json.dumps(line) + "\n").encode())
        await self.process.stdin.drain()
        return json.loads(await asyncio.wait_for(self.process.stdout.readline(), timeout))

    async def stop(self) -> int:
        if self.process.returncode is None:
            self.process.stdin.write(b'{"op": "stop"}\n')
            await self.process.stdin.drain()
        return await asyncio.wait_for(self.process.wait(), 10.0)


class Coordinator:
    def __init__(self) -> None:
        self.pool = FakePool(_row())
        self.publisher = RoutePublisher({REF: Entry(REF, self.pool)}, epoch=1000)
        self.control = NewerControl(AgentDirectory(), RunSecret(SECRET))
        self.control.serve_routes(self.publisher)
        self.listener = SideListener(AgentApp(self.control).build(), host="127.0.0.1", port=0)
        self.url = ""

    async def start(self) -> None:
        self.url = f"http://127.0.0.1:{await self.listener.start()}"

    def change(self, row: ModelRoutes) -> None:
        self.pool.row = row
        self.publisher.notify()

    def restart(self) -> RoutePublisher:
        """A new run: a new epoch, its version back at 1."""
        old = self.publisher
        self.publisher = RoutePublisher({REF: Entry(REF, self.pool)}, epoch=2000)
        self.control.serve_routes(self.publisher)
        old.close()
        return self.publisher

    async def stop(self) -> None:
        self.publisher.close()
        await self.listener.stop()


@pytest.fixture
async def coordinator():
    made = Coordinator()
    await made.start()
    yield made
    await made.stop()


def _counts(rng: random.Random, row: ModelRoutes) -> list[dict]:
    counts = []
    for replica in row.replicas:
        if rng.random() < 0.9:
            load = rng.randint(0, 12)
            counts.append({"key": replica.key, "load": load, "waiting": max(0, load - 4),
                           "queue_full": rng.random() < 0.1})
    return counts


async def test_the_reader_chooses_as_the_gateway_and_follows_the_table(coordinator):
    reader = await Reader.start(coordinator.url)
    try:
        first = coordinator.publisher.current()
        assert await reader.ask({"op": "await", "epoch": first.epoch,
                                 "version": first.version}) == {"epoch": 1000, "version": 1}

        # 1. Fifty seeded routes, each as the gateway chooses in process.
        rng = random.Random(15)
        chooser = RouteChooser(model="m")
        for _ in range(50):
            body = json.dumps({"prompt": rng.choice(PROMPTS)})
            headers = {"X-Session-Id": f"s{rng.randrange(3)}"} if rng.random() < 0.5 else {}
            counts = _counts(rng, coordinator.pool.row)
            meter = Meter()
            try:
                want = chooser.choose(coordinator.pool.row,
                                      {c["key"]: ReplicaCount(c["load"], c["waiting"],
                                                              c["queue_full"]) for c in counts},
                                      chooser.read(body.encode(), headers), meter)
            except Saturated:
                want, meter.reason = None, "saturated"
            got = await reader.ask({"op": "route", "model": "m", "mode": "gpu", "body": body,
                                    "headers": headers, "counts": counts})
            assert (got["key"], got["reason"]) == (want, meter.reason)

        # 2. A change is seen within the staleness bound.
        began = time.monotonic()
        coordinator.change(_row(2))
        changed = coordinator.publisher.current()
        await reader.ask({"op": "await", "epoch": changed.epoch, "version": changed.version})
        assert time.monotonic() - began < STALENESS
        for _ in range(3):
            coordinator.change(_row(3 if coordinator.pool.row.replicas[2:] == () else 2))
        assert coordinator.publisher.current().version > 1

        # 3. A restarted coordinator's new epoch is adopted, its version lower.
        restarted = coordinator.restart().current()
        assert restarted.version == 1
        assert await reader.ask({"op": "await", "epoch": 2000, "version": 1}) == {
            "epoch": 2000, "version": 1}
    finally:
        assert await reader.stop() == 0


async def test_a_wrong_secret_exits_2(coordinator):
    reader = await Reader.start(coordinator.url, secret="wrong")
    assert await asyncio.wait_for(reader.process.wait(), 10.0) == 2


class Meter:
    def __init__(self) -> None:
        self.reason = ""

    def routed(self, reason: str) -> None:
        self.reason = reason

    def prefix_chunks(self, matched: int, missed: int) -> None:
        pass

    def saturated(self, action: str) -> None:
        pass
