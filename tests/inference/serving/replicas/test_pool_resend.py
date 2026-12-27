"""``WorkerPool(resend_unsent=True)`` (agent processes): a request that never reached an engine
is sent again until ``load_wait_seconds``: its start lost with its agent, its replica ended
while it waited for a slot, or its connection refused. Never once sending began; and without
the flag, 0.12's behaviour."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from omnia_infer.inference.agents.node import AgentLost, NotForwarded
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.inference.serving.replicas.request_queue import LoadTimeout
from omnia_infer.inference.serving.replicas.worker import Worker
from omnia_infer.inference.serving.scheduling.placement import Seat
from tests.helpers import FakeWorkers, gpu, until


class Place:
    """Hands out ``nvidia:0`` once its scripted errors are used up."""

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0

    async def __call__(self):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return Seat(gpu(0))


def _pool(tmp_path, resend=True, **kwargs):
    pool = WorkerPool("m", 1000, tmp_path, launch_factory=lambda port, device, offload: None,
                      resend_unsent=resend, **kwargs)
    pool.resend_pause_seconds = 0.01
    return pool


def _refusing_once(monkeypatch, error):
    fake_send = Worker.send
    calls = []

    async def send(worker, method, path, body, headers):
        calls.append(1)
        if len(calls) == 1:
            raise error
        return await fake_send(worker, method, path, body, headers)

    monkeypatch.setattr(Worker, "send", send)
    return calls


async def test_a_start_lost_with_its_agent_is_sent_again(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    place = Place(AgentLost("nvidia-0 exited"))
    response, _worker = await _pool(tmp_path).forward(place, "POST", "/x", b"", {})
    assert response == "m on nvidia:0" and place.calls == 2


@pytest.mark.parametrize("error", [httpx.ConnectError("refused"),
                                   httpx.ConnectTimeout("no answer"),
                                   NotForwarded("its node did not forward it")])
async def test_a_refused_connection_is_sent_again(tmp_path, monkeypatch, error):
    FakeWorkers(monkeypatch)
    calls = _refusing_once(monkeypatch, error)
    response, _worker = await _pool(tmp_path).forward(Place(), "POST", "/x", b"", {})
    assert response == "m on nvidia:0" and len(calls) == 2


async def test_a_replica_that_ended_while_a_request_waited_for_its_slot(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    fakes.hold(fakes.reply, "m")
    pool, place = _pool(tmp_path, max_concurrency=1), Place()
    first = asyncio.ensure_future(pool.forward(place, "POST", "/x", b"", {}))
    await until(lambda: pool.in_flight() == 1)
    second = asyncio.ensure_future(pool.forward(place, "POST", "/x", b"", {}))
    await until(lambda: pool.waiting() == 1)
    pool.workers[0]._group.code = -1  # its agent was lost
    fakes.reply["m"].set()
    assert (await first)[0] == "m on nvidia:0", "it had started: it finishes"
    assert (await asyncio.wait_for(second, 2.0))[0] == "m on nvidia:0"
    assert fakes.models_launched() == ["m", "m"] and place.calls == 2


async def test_a_failure_after_sending_began_is_never_sent_again(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    calls = _refusing_once(monkeypatch, httpx.ReadError("reset mid-reply"))
    with pytest.raises(httpx.ReadError):
        await _pool(tmp_path).forward(Place(), "POST", "/x", b"", {})
    assert len(calls) == 1


async def test_past_the_load_wait_it_is_model_not_ready(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool = _pool(tmp_path)
    pool.load_wait_seconds = 0.2
    place = Place(*[AgentLost("gone")] * 1000)
    with pytest.raises(LoadTimeout, match="could not take the request"):
        await pool.forward(place, "POST", "/x", b"", {})
    assert place.calls > 1


async def test_without_the_flag_nothing_is_sent_again(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    with pytest.raises(AgentLost):
        await _pool(tmp_path, resend=False).forward(Place(AgentLost("gone")), "POST", "/x",
                                                    b"", {})
    calls = _refusing_once(monkeypatch, httpx.ConnectError("refused"))
    with pytest.raises(httpx.ConnectError):
        await _pool(tmp_path, resend=False).forward(Place(), "POST", "/x", b"", {})
    assert len(calls) == 1
