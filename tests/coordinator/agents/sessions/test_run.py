"""``RemoteRun``: a run on an agent process as a process tree: ``poll`` None until it ends (0
stopped, 1 failed or vanished, LOST), one ``unload`` to stop it, its failures raised as the
coordinator's own refusals, and ``AgentLost`` once its agent is gone."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.coordinator.agents import AgentSession, RemoteRun
from omnia_infer.core.contracts.agent.messages import LoadOrder
from omnia_infer.core.contracts.agent.node import AgentLost, ReplicaStartFailed
from omnia_infer.core.contracts.agent.protocol import ReasonCode, Registration
from omnia_infer.core.contracts.engine.launch import InsufficientMemory
from omnia_infer.core.devices import DevicesInUse
from tests.helpers import gpu


def _run():
    session = AgentSession("nvidia-0", 1, Registration("nvidia-0"), expires_at=10.0)
    return session, session.start(LoadOrder("m#1", gpu(0), model="m", generation=2), None)


async def test_poll_is_none_until_it_ends_then_its_code():
    _session, run = _run()
    assert run.poll() is None
    run.on_spawned(42)
    run.on_ready()
    assert run.poll() is None and run.pid == 42
    run.on_stopped()
    assert run.poll() == 0
    run.on_lost("lease")
    assert run.poll() == 0, "the first end wins"


@pytest.mark.parametrize("end, code", [(lambda run: run.on_ended(), 1),
                                       (lambda run: run.on_failed(ReasonCode.START_FAILED, "x"),
                                        1),
                                       (lambda run: run.on_lost("exited"), RemoteRun.LOST)])
async def test_each_end_has_its_code(end, code):
    _session, run = _run()
    end(run)
    assert run.poll() == code


async def test_terminate_and_kill_send_one_unload_and_nothing_once_ended():
    session, run = _run()
    run.terminate()
    run.kill()
    commands = await session.take(acked=1, wait=0)
    assert [(c.kind, c.unload.replica_id, c.unload.generation) for c in commands] == [
        ("unload", "m#1", 2)]
    _session, ended = _run()
    ended.on_stopped()
    ended.terminate()
    assert await _session.take(acked=1, wait=0) == ()


async def test_exited_and_gone_wait_for_the_end():
    _session, run = _run()
    assert not await run.exited(within=0.01)
    asyncio.get_running_loop().call_later(0.02, run.on_stopped)
    assert await run.exited(within=5.0)
    assert await run.gone(within=0.01)


@pytest.mark.parametrize("code, refusal", [
    (ReasonCode.INSUFFICIENT_MEMORY, InsufficientMemory),
    (ReasonCode.IN_USE_BY_ANOTHER_USER, DevicesInUse),
    (ReasonCode.START_FAILED, ReplicaStartFailed),
    (ReasonCode.UNKNOWN_REPLICA, ReplicaStartFailed),
    (ReasonCode.INVALID_LAUNCH, ReplicaStartFailed),
    (ReasonCode.UNSPECIFIED, ReplicaStartFailed),
])
async def test_each_failure_is_raised_as_its_refusal(code, refusal):
    _session, run = _run()
    run.on_failed(code, "why")
    with pytest.raises(refusal, match="why"):
        await run.spawned()
    with pytest.raises(refusal):
        await run.ready()


def test_the_failure_table_covers_every_code_but_unspecified():
    assert set(RemoteRun.FAILURES) == set(ReasonCode) - {ReasonCode.UNSPECIFIED}


async def test_spawned_then_lost_raises_agent_lost_from_ready_only():
    _session, run = _run()
    run.on_spawned(7)
    await run.spawned()
    waiting = asyncio.ensure_future(run.ready())
    await asyncio.sleep(0)
    run.on_lost("lease")
    with pytest.raises(AgentLost, match="nvidia-0"):
        await waiting


async def test_ready_after_ready_returns_whatever_happens_later():
    _session, run = _run()
    run.on_ready()
    run.on_lost("exited")
    await run.spawned()
    await run.ready()
