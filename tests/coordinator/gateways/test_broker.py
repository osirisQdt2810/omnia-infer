"""``AdmissionBroker``: the supervisor's side of central admission (D29). A gateway worker's
``Admit`` is admitted by the same pool code one process runs, and its release settles what one
process settles after its own send."""

from __future__ import annotations

import asyncio
import contextlib
import json

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.admission import PoolAdmission
from omnia_infer.coordinator.gateways.broker import AdmissionBroker
from omnia_infer.coordinator.placement import EngineBusy
from omnia_infer.coordinator.replicas.pool import ReplicaPool
from omnia_infer.core.contracts.admission.grant import Outcome
from omnia_infer.core.contracts.admission.refusals import (
    DevicesInUse,
    Displaced,
    InsufficientMemory,
    LoadTimeout,
    QueueFull,
    RefusalReason,
    Saturated,
)
from omnia_infer.core.contracts.agent.node import AgentLost
from omnia_infer.core.contracts.gateway.messages import Admit, Admitted, FlowTerms, Refused
from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.router import RouteChooser
from tests.fakes.asking import to_model
from tests.fakes.managers import local_manager
from tests.helpers import FakeRuns, fake_probe, gpu, until

REF = ModelRef("m", Mode.GPU)


def _manager(tmp_path, *, replicas: int = 1, concurrency: int = 1, **kwargs):
    manager = local_manager({"nvidia": fake_probe([gpu(i) for i in range(replicas)])},
                           max_gpus=replicas)
    pool = ReplicaPool("m", 1000, launch_factory=lambda port, device, offload: None,
                      max_concurrency=concurrency, max_replicas=replicas,
                      routing=RoutingSettings() if replicas > 1 else None, **kwargs)
    manager.register(REF, "text", pool, "nvidia", "vllm")
    return manager, pool


async def _running(manager, pool, replicas: int) -> None:
    """Start ``replicas`` replicas, through the manager's own placement."""
    for _ in range(replicas):
        replica, _queue = pool._new_replica()
        replica.begin(manager._place_for(manager._entries[REF]), pool.load_wait_seconds)
        await replica.started()


def _admit(call: int, body: bytes = b"", flow: FlowTerms | None = None, **kwargs) -> Admit:
    digest = RouteChooser.read(body, {}).digest() if body else None
    return Admit(call, "m", "gpu", f"req-{call}", digest, flow, **kwargs)


def _index(pool: ReplicaPool, key: str) -> int:
    return next(i for i, w in enumerate(pool.replicas) if key == f"{w.replica_id}/{w.generation}")


def _asked(broker: AdmissionBroker, worker_id: str, admit: Admit) -> asyncio.Future:
    """``admit``, as the channel passes it on: its answer."""
    answer = asyncio.get_running_loop().create_future()
    broker.admit(worker_id, admit, answer.set_result)
    return answer


@pytest.fixture
def fakes(monkeypatch):
    return FakeRuns(monkeypatch)


async def test_the_grant_is_the_replica_forward_would_choose(tmp_path, fakes):
    """Two prompts at once (the second goes to the idle replica), then each again (affinity
    sends it back where it went): the broker and one process choose alike."""
    a, b = (json.dumps({"messages": [{"role": "user", "content": c * 1100}]}).encode()
            for c in "ab")
    broker_side, oracle_side = _manager(tmp_path, replicas=2), _manager(tmp_path, replicas=2)
    for manager, pool in (broker_side, oracle_side):
        await _running(manager, pool, 2)
    broker, pool = AdmissionBroker(broker_side[0].admission), broker_side[1]
    first = await _asked(broker, "gw-0", _admit(1, a))
    second = await _asked(broker, "gw-1", _admit(1, b))
    for answer, worker in ((first, "gw-0"), (second, "gw-1")):
        broker.release(worker, answer.ticket, Outcome.DONE)
    granted = [_index(pool, first.key), _index(pool, second.key)]
    for call, body in ((2, a), (3, b)):
        answer = await _asked(broker, "gw-0", _admit(call, body))
        broker.release("gw-0", answer.ticket, Outcome.DONE)
        granted.append(_index(pool, answer.key))

    manager, pool = oracle_side
    fakes.hold(fakes.reply, "m")
    held = [asyncio.ensure_future(to_model(manager, REF, "POST", "/x", body, {}))
            for body in (a,)]
    await until(lambda: pool.in_flight() == 1)
    held.append(asyncio.ensure_future(to_model(manager, REF, "POST", "/x", b, {})))
    await until(lambda: pool.in_flight() == 2)
    fakes.reply["m"].set()
    forwarded = [pool.replicas.index(replica) for _response, replica in await asyncio.gather(*held)]
    for body in (a, b):
        _response, replica = await to_model(manager, REF, "POST", "/x", body, {})
        forwarded.append(pool.replicas.index(replica))
    assert granted == forwarded == [0, 1, 0, 1]


async def test_the_grant_names_the_replica_and_done_frees_the_slot(tmp_path, fakes):
    manager, pool = _manager(tmp_path)
    broker = AdmissionBroker(manager.admission)
    answer = await _asked(broker, "gw-0", _admit(1))
    replica = pool.replicas[0]
    assert isinstance(answer, Admitted) and answer.call == 1 and answer.ticket >= 1
    assert answer.key == f"{replica.replica_id}/{replica.generation}"
    assert answer.base_url == f"http://127.0.0.1:{replica.port}" and not answer.proxied
    assert answer.headers == {} and answer.predicted_tokens is None
    assert answer.waited_seconds >= 0 and not answer.resend_unsent
    assert pool.in_flight() == 1 and broker.held() == 1
    broker.release("gw-0", answer.ticket, Outcome.DONE)
    await until(lambda: pool.in_flight() == 0)
    assert broker.held() == 0 and replica.streams == 0


async def test_the_grant_carries_what_its_engine_says_of_its_connections(tmp_path, fakes):
    manager, _pool = _manager(tmp_path, keeps_connections=False)
    broker = AdmissionBroker(manager.admission)
    answer = await _asked(broker, "gw-0", _admit(1))
    assert answer.headers == {"Connection": "close"} and not answer.proxied
    broker.release("gw-0", answer.ticket, Outcome.DONE)


@pytest.mark.parametrize("fair", [True, False])
async def test_a_stream_keeps_its_slot_in_a_fair_room_until_it_ends(tmp_path, fakes, fair):
    manager, pool = _manager(tmp_path, fair_queues=fair)
    broker = AdmissionBroker(manager.admission)
    flow = FlowTerms("team-a", 1.0, 1) if fair else None
    answer = await _asked(broker, "gw-0", _admit(1, flow=flow))
    broker.release("gw-0", answer.ticket, Outcome.STREAMING)
    replica, room = pool.replicas[0], pool._queues[0]
    await until(lambda: replica.streams == 1)
    assert pool.in_flight() == 0 and room._streams == (1 if fair else 0)
    waiting = _asked(broker, "gw-1", _admit(2, flow=flow))
    if fair:
        await until(lambda: room.waiting == 1)  # the stream still holds the one slot
        assert not waiting.done()
    broker.stream_ended("gw-0", answer.ticket)
    broker.stream_ended("gw-0", answer.ticket)  # once
    assert replica.streams == 0 and room._streams == 0
    second = await waiting
    assert isinstance(second, Admitted)
    broker.release("gw-1", second.ticket, Outcome.DONE)


async def test_a_cancelled_admit_leaves_its_room(tmp_path, fakes):
    manager, pool = _manager(tmp_path)
    broker = AdmissionBroker(manager.admission)
    first = await _asked(broker, "gw-0", _admit(1))
    waiting = _asked(broker, "gw-0", _admit(2))
    await until(lambda: pool._queues[0].waiting == 1)
    broker.cancel("gw-0", 2)
    answer = await waiting
    assert isinstance(answer, Refused) and answer.reason is RefusalReason.UNAVAILABLE
    assert pool._queues[0].waiting == 0
    broker.cancel("gw-0", 1)  # admitted already: the worker releases it instead
    assert pool.in_flight() == 1
    broker.release("gw-0", first.ticket, Outcome.DONE)


async def test_an_admit_withdrawn_as_its_slot_is_handed_to_it_gives_it_back(
        tmp_path, fakes, monkeypatch):
    """Python 3.10's ``wait_for`` may swallow a cancel that comes with the slot."""
    manager, pool = _manager(tmp_path)
    admit, never = manager.admit, asyncio.Event()

    async def deaf(*args):
        grant = await admit(*args)
        with contextlib.suppress(asyncio.CancelledError):
            await never.wait()
        return grant

    monkeypatch.setattr(manager, "admit", deaf)
    broker = AdmissionBroker(manager.admission)
    waiting = _asked(broker, "gw-0", _admit(1))
    await until(lambda: pool.in_flight() == 1)
    broker.cancel("gw-0", 1)
    answer = await waiting
    assert isinstance(answer, Refused) and answer.reason is RefusalReason.UNAVAILABLE
    assert (pool.in_flight(), broker.held(), pool._queues[0]._semaphore._value) == (0, 0, 1)


async def test_a_stream_ended_in_the_same_read_as_its_release_frees_its_slot(tmp_path, fakes):
    """Review: ``Release(STREAMING)`` and ``StreamEnded`` read in one buffer reach the broker
    with nothing in between; the end must not be lost (a fair room's slot kept)."""
    manager, pool = _manager(tmp_path, concurrency=1, fair_queues=True)
    broker = AdmissionBroker(manager.admission)
    flow = FlowTerms("t", 1.0, 1)
    first = await _asked(broker, "gw-0", _admit(1, flow=flow))
    broker.release("gw-0", first.ticket, Outcome.STREAMING)
    broker.stream_ended("gw-0", first.ticket)
    await until(lambda: broker.held() == 0 and pool.in_flight() == 0)
    room = pool._queues[0]
    assert (room._streams, pool.replicas[0].streams) == (0, 0)
    second = await asyncio.wait_for(_asked(broker, "gw-0", _admit(2, flow=flow)), 5)
    assert isinstance(second, Admitted)  # the one slot is free
    broker.release("gw-0", second.ticket, Outcome.DONE)


async def test_a_worker_forgotten_before_its_stream_settled_leaves_no_stream(tmp_path, fakes):
    manager, pool = _manager(tmp_path, concurrency=1, fair_queues=True)
    broker = AdmissionBroker(manager.admission)
    flow = FlowTerms("t", 1.0, 1)
    first = await _asked(broker, "gw-0", _admit(1, flow=flow))
    broker.release("gw-0", first.ticket, Outcome.STREAMING)
    broker.forget("gw-0")  # its stream's EOF read with the release
    await until(lambda: broker.held() == 0 and pool.in_flight() == 0)
    assert (pool._queues[0]._streams, pool.replicas[0].streams) == (0, 0)


async def test_forget_releases_everything_a_worker_held(tmp_path, fakes):
    manager, pool = _manager(tmp_path, concurrency=2, fair_queues=True)
    broker = AdmissionBroker(manager.admission)
    flow = FlowTerms("t", 1.0, 1)
    streaming = await _asked(broker, "gw-0", _admit(1, flow=flow))
    broker.release("gw-0", streaming.ticket, Outcome.STREAMING)
    await until(lambda: pool.replicas[0].streams == 1)
    held = await _asked(broker, "gw-0", _admit(2, flow=flow))
    waiting = _asked(broker, "gw-0", _admit(3, flow=flow))
    await until(lambda: pool._queues[0].waiting == 1)
    assert isinstance(held, Admitted)
    assert broker.forget("gw-0") == 2
    await until(lambda: pool.in_flight() == 0)
    assert isinstance(await waiting, Refused)
    room = pool._queues[0]
    assert (room.in_flight, room.waiting, room._streams, pool.replicas[0].streams) == (0, 0, 0, 0)
    assert broker.held() == 0 and broker.forget("gw-0") == 0


@pytest.mark.parametrize("raised, reason, retry_after, reason_code", [
    (QueueFull("the queue is full; try again shortly"), RefusalReason.QUEUE_FULL, 0, ""),
    (Displaced("its place went to another"), RefusalReason.DISPLACED, 0, ""),
    (LoadTimeout("not loaded within 1s"), RefusalReason.LOAD_TIMEOUT, 0, ""),
    (Saturated("every replica of 'm' is saturated", retry_after=7), RefusalReason.SATURATED,
     7, ""),
    (InsufficientMemory("nvidia:0 is short"), RefusalReason.INSUFFICIENT_MEMORY, 0,
     "insufficient_memory"),
    (DevicesInUse.everywhere(), RefusalReason.IN_USE_BY_ANOTHER_USER, 0,
     "in_use_by_another_user"),
    (EngineBusy("no room"), RefusalReason.ENGINE_BUSY, 0, ""),
    (RuntimeError("a bug"), RefusalReason.UNAVAILABLE, 0, ""),
], ids=lambda value: type(value).__name__ if isinstance(value, Exception) else None)
async def test_each_not_now_maps_to_its_reason_with_its_own_words(tmp_path, fakes, monkeypatch,
                                                                   raised, reason, retry_after,
                                                                   reason_code):
    manager, pool = _manager(tmp_path)

    async def refuse(*args):
        raise raised

    monkeypatch.setattr(pool, "_choose", refuse)
    answer = await _asked(AdmissionBroker(manager.admission), "gw-0", _admit(5))
    assert answer == Refused(5, reason, str(raised), retry_after, reason_code)


async def test_an_unregistered_model_is_not_registered(tmp_path, fakes):
    manager, _pool = _manager(tmp_path)
    answer = await _asked(AdmissionBroker(manager.admission), "gw-0", Admit(1, "other", "gpu"))
    assert answer.reason is RefusalReason.NOT_REGISTERED
    assert "other" in answer.message and not answer.message.startswith('"')


async def test_a_lost_agent_is_admitted_again_with_resend(tmp_path, fakes, monkeypatch):
    manager, pool = _manager(tmp_path, resend_unsent=True)
    monkeypatch.setattr(PoolAdmission, "resend_pause_seconds", 0.01)
    original, tries = pool._choose, []

    async def lost_once(*args):
        tries.append(True)
        if len(tries) == 1:
            raise AgentLost("gpu-0 was lost")
        return await original(*args)

    monkeypatch.setattr(pool, "_choose", lost_once)
    answer = await _asked(AdmissionBroker(manager.admission), "gw-0", _admit(1))
    assert isinstance(answer, Admitted) and answer.resend_unsent and len(tries) == 2


async def test_a_lost_agent_past_the_wait_is_a_load_timeout(tmp_path, fakes, monkeypatch):
    manager, pool = _manager(tmp_path, resend_unsent=True)
    monkeypatch.setattr(PoolAdmission, "resend_pause_seconds", 0.01)

    async def lost(*args):
        raise AgentLost("gpu-0 was lost")

    monkeypatch.setattr(pool, "_choose", lost)
    answer = await _asked(AdmissionBroker(manager.admission), "gw-0", _admit(1, wait_seconds=0.05))
    assert answer.reason is RefusalReason.LOAD_TIMEOUT
    assert answer.message == "'m' could not take the request within 300s: gpu-0 was lost"


async def test_a_precise_route_says_its_predicted_tokens(tmp_path, fakes, monkeypatch):
    manager, pool = _manager(tmp_path)
    original = pool._choose

    async def predicted(*args):
        replica, queue, _none = await original(*args)
        return replica, queue, 32

    monkeypatch.setattr(pool, "_choose", predicted)
    answer = await _asked(AdmissionBroker(manager.admission), "gw-0", _admit(1))
    assert answer.predicted_tokens == 32


# --- 0.19: the supervisor keys a worker's prompt (D31) ------------------------------------------
class Keying:
    """``ReplicaPool.keyed``'s stand-in: records each call, answers block keys, and may wait."""

    def __init__(self, blocks=(1, 2, 3)) -> None:
        self.calls, self.blocks = [], blocks
        self.gate = asyncio.Event()
        self.gate.set()

    async def __call__(self, request, path, body):
        import dataclasses

        self.calls.append((path, body))
        await self.gate.wait()
        return dataclasses.replace(request, blocks=self.blocks, block_tokens=16,
                                   prompt_tokens=48)


def _prompted(call: int, body: bytes, **kwargs) -> Admit:
    from omnia_infer.core.contracts.gateway.messages import PromptInput

    return _admit(call, body, prompt=PromptInput("/v1/chat/completions", body.decode()),
                  **kwargs)


BODY = json.dumps({"messages": [{"role": "user", "content": "k" * 1100}]}).encode()


async def test_a_prompt_is_keyed_by_the_pool_before_it_is_admitted(tmp_path, fakes, monkeypatch):
    manager, pool = _manager(tmp_path)
    await _running(manager, pool, 1)
    keying = Keying()
    monkeypatch.setattr(pool, "keyed", keying)
    seen, admit = [], manager.admit
    monkeypatch.setattr(manager, "admit", lambda ref, request, flow: (
        seen.append(request), admit(ref, request, flow))[1])
    broker = AdmissionBroker(manager.admission)
    answer = await _asked(broker, "gw-0", _prompted(1, BODY))
    broker.release("gw-0", answer.ticket, Outcome.DONE)
    assert keying.calls == [("/v1/chat/completions", BODY)]
    assert seen[0].blocks == (1, 2, 3) and seen[0].chunks


async def test_blocks_a_worker_sent_are_used_as_given(tmp_path, fakes, monkeypatch):
    import dataclasses

    from omnia_infer.core.contracts.gateway.messages import PromptInput

    manager, pool = _manager(tmp_path)
    await _running(manager, pool, 1)
    keying = Keying()
    monkeypatch.setattr(pool, "keyed", keying)
    digest = dataclasses.replace(RouteChooser.read(BODY, {}).digest(),
                                 blocks=("00000000000000ff",), block_tokens=16)
    admit = Admit(1, "m", "gpu", "r", digest, None, 0.0,
                  PromptInput("/v1/chat/completions", BODY.decode()))
    broker = AdmissionBroker(manager.admission)
    answer = await _asked(broker, "gw-0", admit)
    broker.release("gw-0", answer.ticket, Outcome.DONE)
    assert keying.calls == []


async def test_a_cancel_while_keying_withdraws_the_admit(tmp_path, fakes, monkeypatch):
    manager, pool = _manager(tmp_path)
    await _running(manager, pool, 1)
    keying = Keying()
    keying.gate.clear()
    monkeypatch.setattr(pool, "keyed", keying)
    broker = AdmissionBroker(manager.admission)
    waiting = _asked(broker, "gw-0", _prompted(1, BODY))
    await until(lambda: keying.calls)
    broker.cancel("gw-0", 1)
    answer = await waiting
    assert isinstance(answer, Refused) and answer.reason is RefusalReason.UNAVAILABLE
    assert broker.held() == 0 and pool.in_flight() == 0
