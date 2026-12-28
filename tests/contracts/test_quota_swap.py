"""The quota leases' swap test (D16, D24): two gateways in processes of their own, started
through ``OMNIA_INFER_QUOTA_GATEWAY_COMMAND`` (a JSON argv prefix; ``python -m
tests.fakes.quota_gateway`` by default, ``--url U --id G`` appended, the secret in
``OMNIA_INFER_QUOTA_SECRET``), lease from one ledger served on the coordinator's control
listener, and together never admit more than one quota allows: requests a minute, concurrency
(a killed gateway's slots coming back after the lease's ttl) and tokens a minute. A wrong secret
ends a gateway with exit 2, and every reply here carries fields it does not know."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time

import pytest

from omnia_infer.bootstrap.listener import SideListener
from omnia_infer.coordinator.agents import AgentDirectory
from omnia_infer.coordinator.agents.listener.app import AgentApp
from omnia_infer.coordinator.agents.listener.control import AgentControl, RunSecret
from omnia_infer.coordinator.quota.ledger import QuotaLedger
from omnia_infer.core.home.tables.tenants import TenancySettings, TenantPolicy

GATEWAY_COMMAND_ENV = "OMNIA_INFER_QUOTA_GATEWAY_COMMAND"
SECRET_ENV = "OMNIA_INFER_QUOTA_SECRET"
SECRET = "the-run-secret"
#: A lapse quick enough for a test; the gateways flush well inside it.
TTL, FLUSH = 1.5, 0.3
SETTINGS = TenancySettings(TenantPolicy(), {
    "rpm": TenantPolicy(requests_per_minute=120),
    "slots": TenantPolicy(concurrent=4),
    "tokens": TenantPolicy(tokens_per_minute=1000),
})


class NewerControl(AgentControl):
    """Every ``Lease`` reply carries fields a newer ledger might write."""

    async def lease(self, body: bytes, node: str = "") -> dict:
        reply = await super().lease(body, node)
        reply["region"] = "rack-2"
        for grant in reply.get("grants", []):
            grant["burst"] = 9
            grant.setdefault("terms", {})["colour"] = "blue"
        return reply


class Gateway:
    """One gateway process and its JSON lines."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self.process = process

    @classmethod
    async def start(cls, url: str, gateway_id: str, secret: str = SECRET) -> Gateway:
        prefix = json.loads(os.environ.get(GATEWAY_COMMAND_ENV, "null")) or [
            sys.executable, "-m", "tests.fakes.quota_gateway"]
        process = await asyncio.create_subprocess_exec(
            *prefix, "--url", url, "--id", gateway_id, "--flush-seconds", str(FLUSH),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            env={**os.environ, SECRET_ENV: secret})
        return cls(process)

    async def ask(self, line: dict, timeout: float = 10.0) -> dict:
        self.process.stdin.write((json.dumps(line) + "\n").encode())
        await self.process.stdin.drain()
        raw = await asyncio.wait_for(self.process.stdout.readline(), timeout)
        assert raw, f"the gateway ended ({await self.process.wait()})"
        return json.loads(raw)

    async def admit(self, tenant: str) -> dict:
        return await self.ask({"op": "admit", "tenant": tenant, "model": "m"})

    async def end(self, key: str, prompt: int = 0, completion: int = 0) -> None:
        await self.ask({"op": "end", "id": key,
                        "usage": {"prompt_tokens": prompt, "completion_tokens": completion}})

    async def stop(self) -> int:
        if self.process.returncode is None:
            try:
                self.process.stdin.write(b'{"op": "stop"}\n')
                await self.process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
        return await asyncio.wait_for(self.process.wait(), 10.0)


class Ledger:
    def __init__(self) -> None:
        self.ledger = QuotaLedger(SETTINGS)
        control = NewerControl(AgentDirectory(), RunSecret(SECRET))
        control.serve_quota(self.ledger)
        self.listener = SideListener(AgentApp(control).build(), host="127.0.0.1", port=0)
        self.url = ""

    async def start(self) -> None:
        self.url = f"http://127.0.0.1:{await self.listener.start()}"


@pytest.fixture
async def ledger(monkeypatch):
    monkeypatch.setattr(QuotaLedger, "lease_ttl_seconds", TTL)
    made = Ledger()
    await made.start()
    yield made
    await made.listener.stop()


@pytest.fixture
async def gateways(ledger):
    pair = [await Gateway.start(ledger.url, f"gw-{i}") for i in (1, 2)]
    yield pair
    for gateway in pair:
        await gateway.stop()


async def test_two_gateways_never_admit_more_than_one_minute_allows(ledger, gateways):
    admitted, first = [], []

    async def hammer(gateway: Gateway, until: float) -> None:
        while time.monotonic() < until:
            answer = await gateway.admit("rpm")
            if "id" in answer:
                if not first:
                    first.append(time.monotonic())
                admitted.append(time.monotonic())
                await gateway.end(answer["id"])
            else:
                assert answer["refused"] == "requests_per_minute" and answer["retry_after"] >= 1
                await asyncio.sleep(0.01)

    until = time.monotonic() + 3.0
    await asyncio.gather(*(hammer(g, until) for g in gateways))
    # The bucket refills from its first take, a round trip before the first admission seen
    # here: a quarter second of slack for it (half a request).
    window = admitted[-1] - first[0] + 0.25
    chunk = -(-120 // 20)
    assert len(admitted) <= 120 + 2 * window
    assert len(admitted) >= 120 - 2 * chunk, (len(admitted), window)


async def test_concurrency_holds_across_both_and_a_killed_gateway_s_slots_come_back(
        ledger, gateways):
    one, two = gateways
    held = [await one.admit("slots"), await one.admit("slots"), await two.admit("slots"),
            await two.admit("slots")]
    assert all("id" in answer for answer in held)
    refused = await one.admit("slots")
    assert refused == {"refused": "concurrent", "retry_after": 1}
    two.process.kill()
    await two.process.wait()
    began = time.monotonic()
    while "id" not in (answer := await one.admit("slots")):
        assert time.monotonic() - began < TTL + 2 * FLUSH + 1.0, answer
        await asyncio.sleep(0.05)
    assert time.monotonic() - began >= 0.5  # not before the lease could lapse
    assert ledger.ledger.view("slots")["slots_held"] <= 4


async def test_tokens_spent_through_one_gateway_make_the_other_refuse(ledger, gateways):
    one, two = gateways
    answer = await one.admit("tokens")
    await one.end(answer["id"], prompt=4000, completion=1000)
    assert await one.ask({"op": "flush"}) == {"flushed": True}
    refused = await two.admit("tokens")
    assert refused["refused"] == "tokens_per_minute" and refused["retry_after"] > 200
    assert ledger.ledger.view("tokens")["today"]["prompt_tokens"] == 4000


async def test_a_wrong_secret_ends_the_gateway_with_exit_2(ledger):
    gateway = await Gateway.start(ledger.url, "gw-x", secret="not-it")
    gateway.process.stdin.write(b'{"op": "admit", "tenant": "rpm", "model": "m"}\n')
    await gateway.process.stdin.drain()
    assert await asyncio.wait_for(gateway.process.wait(), 10.0) == 2
