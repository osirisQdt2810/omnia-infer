"""``LineAdmission``: how a gateway worker asks for a place. What it reads of a request and when,
whose prompt goes with the question, where the place is, how its ticket is released, and how a model
the supervisor has no pool of is ensured and asked for once more."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.contracts.admission.flow import Flow
from omnia_infer.core.contracts.admission.grant import Ask, Outcome
from omnia_infer.core.contracts.admission.refusals import QueueFull
from omnia_infer.core.contracts.gateway.messages import Admitted, Ensured, Failure, PromptInput
from omnia_infer.core.contracts.routing.routes import (
    AdmissionLimits,
    ModelRoutes,
    RouteProfile,
    RouteReplica,
    RouteState,
    RouteTableSnapshot,
)
from omnia_infer.core.contracts.routing.source import RecordedRouteTableSource
from omnia_infer.core.telemetry import RequestContext
from omnia_infer.gateway.link.admission import EngineConnections, LineAdmission
from omnia_infer.gateway.link.channel import NotRegistered, RemoteFailure

REF = ModelRef("m", Mode.GPU)
PROMPT = json.dumps({"messages": [{"role": "user", "content": "x" * 1100}]}).encode()
GRANT = Admitted(1, 9, "m#1/1", "http://127.0.0.1:9001", waited_seconds=0.25)


def _table(*replicas: RouteReplica, profile: bool = True, wait: float = 300.0):
    row = ModelRoutes("m", "gpu", "text", "vllm", 2, RouteProfile() if profile else None,
                      AdmissionLimits(load_wait_seconds=wait), False, replicas)
    return RecordedRouteTableSource([RouteTableSnapshot(1, 1, (row,))])


READY = RouteReplica("m#1/1", RouteState.READY, base_url="http://127.0.0.1:9001")


class Channel:
    """The worker's channel, scripted: each admit answers the next of ``grants`` (an
    exception is raised)."""

    def __init__(self, *grants: Any, ensured: Ensured | None = None) -> None:
        self.grants = list(grants)
        self.ensured = ensured or Ensured(0)
        self.admits: list = []
        self.released: list = []
        self.ended: list = []
        self.ensures = 0

    async def admit(self, admit):
        self.admits.append(admit)
        grant = self.grants.pop(0)
        if isinstance(grant, Exception):
            raise grant
        return grant

    def release(self, ticket, outcome):
        self.released.append((ticket, outcome))

    def stream_ended(self, ticket):
        self.ended.append(ticket)

    async def ensure(self, model, mode):
        self.ensures += 1
        return self.ensured


def _admission(channel, table, *, default_wait_seconds=300.0, **kwargs) -> LineAdmission:
    return LineAdmission(channel, table, EngineConnections(),
                         default_wait_seconds=default_wait_seconds, **kwargs)


async def _admit(channel, table, path="/x", body=b"{}", **ask):
    return await _admission(channel, table).admit(Ask(REF, path, body, **ask))


@pytest.mark.parametrize("table, read", [
    (_table(READY), True), (_table(READY, profile=False), False), (_table(), False),
], ids=["profile-and-replica", "no-profile", "no-replica"])
async def test_the_body_is_read_only_where_one_process_reads_it(table, read):
    channel = Channel(GRANT)
    await _admit(channel, table, "/v1/chat/completions", PROMPT)
    [admit] = channel.admits
    assert (admit.digest is not None) is read
    assert (admit.model, admit.mode, admit.wait_seconds) == ("m", "gpu", 0.0)
    if read:
        assert len(admit.digest.chunks) == 2


async def test_the_flow_and_the_request_id_travel():
    channel = Channel(GRANT)
    context, token = RequestContext.begin("req-7")
    try:
        await _admit(channel, _table(), flow=Flow("team-a", 2.0, 0), wait_seconds=7.5)
    finally:
        RequestContext.end(token)
    [admit] = channel.admits
    assert admit.request_id == "req-7" and admit.flow.flow() == Flow("team-a", 2.0, 0)
    assert admit.wait_seconds == 7.5


LIVE = RouteReplica("m#1/1", RouteState.READY, base_url="http://127.0.0.1:1",
                    kv_block_tokens=16, tokenize_path="/tokenize")


@pytest.mark.parametrize("replicas, attached", [
    ((LIVE, dataclasses.replace(LIVE, key="m#2/1", kv_block_tokens=32)), True),
    ((dataclasses.replace(LIVE, base_url="https://n.example:1", proxied=True),), True),
    ((dataclasses.replace(LIVE, kv_block_tokens=0),), False),
], ids=["live", "proxied", "not-live"])
async def test_the_prompt_goes_with_the_admit_where_a_replica_streams(replicas, attached):
    """0.19 (D31): a worker never tokenises; the supervisor keys the prompt it sends, even
    for a node-proxied replica (0.18 routed those approximately)."""
    channel = Channel(GRANT)
    await _admit(channel, _table(*replicas), "/v1/chat/completions", PROMPT)
    [admit] = channel.admits
    assert admit.digest.blocks == ()
    if attached:
        assert admit.prompt == PromptInput("/v1/chat/completions", PROMPT.decode())
    else:
        assert admit.prompt is None


@pytest.mark.parametrize("body", [
    b'{"prompt": "x"}',  # no full chunk
    b'{"prompt": "' + b"\xff" * 1200 + b'"}',  # not UTF-8
    b'{"prompt": "' + b"a" * (1 << 20) + b'"}',  # over 1 MiB
], ids=["short", "not-utf8", "too-large"])
async def test_no_prompt_is_sent_that_cannot_be_keyed(body):
    channel = Channel(GRANT)
    await _admit(channel, _table(LIVE), "/v1/completions", body)
    assert channel.admits[0].prompt is None


async def test_token_ids_go_with_the_admit_too():
    channel = Channel(GRANT)
    await _admit(channel, _table(LIVE), "/v1/completions", b'{"prompt": [1, 2, 3]}')
    assert channel.admits[0].prompt is not None


def test_a_prompt_whose_encoding_would_overflow_the_envelope_is_not_sent():
    escaped = ("\u0001" * (600 * 1024)).encode()  # 600 KiB of control characters: 3.5 MiB
    assert PromptInput.of("/v1/completions", escaped) is None
    assert PromptInput.of("/v1/completions", b"a" * (900 * 1024)) is not None


async def test_the_place_is_where_the_supervisor_said_with_what_a_request_carries_there():
    local = await _admit(Channel(GRANT), _table())
    assert (local.key, local.resend_unsent) == ("m#1/1", False)
    assert (local.target.base_url, local.target.proxied, dict(local.target.headers)) == (
        "http://127.0.0.1:9001", False, {})
    node = await _admit(Channel(Admitted(1, 9, "m#1/1", "https://n.example:1", True,
                                         {"Authorization": "Bearer data"}, resend_unsent=True)),
                        _table())
    assert node.target.proxied and node.resend_unsent
    assert dict(node.target.headers) == {"Authorization": "Bearer data"}
    assert node.target.client is not local.target.client, "its certificate is checked"


async def test_its_ticket_is_released_and_a_streams_end_told_once():
    channel, admitted = Channel(GRANT, GRANT), []
    admission = _admission(channel, _table(), on_admit=admitted.append)
    whole, stream = await admission.admit(Ask(REF)), await admission.admit(Ask(REF))
    whole.settle(Outcome.DONE)
    whole.stream_ended()  # a whole reply: nothing to tell
    stream.settle(Outcome.STREAMING)
    assert channel.released == [(9, Outcome.DONE), (9, Outcome.STREAMING)]
    stream.stream_ended()
    stream.stream_ended()
    assert channel.ended == [9] and len(admitted) == 2
    assert all(a < 0 for a in admitted)  # its 0.25 s wait at the supervisor is not overhead


@pytest.mark.parametrize("table, wait", [
    (_table(wait=42.0), 42.0), (_table(wait=0.0), 300.0),
    (RecordedRouteTableSource([RouteTableSnapshot(1, 1, ())]), 300.0),
], ids=["the-rows", "the-row-says-none", "no-row"])
def test_how_long_a_request_may_wait(table, wait):
    assert _admission(Channel(), table).wait_seconds(REF) == wait


async def test_a_model_not_registered_is_ensured_and_asked_once_more():
    channel = Channel(NotRegistered("m"), GRANT)
    await _admit(channel, _table())
    assert channel.ensures == 1 and len(channel.admits) == 2
    with pytest.raises(KeyError):
        await _admit(Channel(NotRegistered("m"), NotRegistered("m")), _table())
    failing = Channel(NotRegistered("m"), ensured=Ensured(1, Failure("not_configured", "no",
                                                                       500)))
    with pytest.raises(RemoteFailure):
        await _admit(failing, _table())


async def test_a_refusal_is_raised_as_it_came():
    with pytest.raises(QueueFull, match="full"):
        await _admit(Channel(QueueFull("full")), _table())


async def test_the_predicted_tokens_are_noted_on_the_request():
    grant = Admitted(1, 9, "m#1/1", "http://127.0.0.1:1", predicted_tokens=32)
    context, token = RequestContext.begin(None)
    try:
        await _admit(Channel(grant), _table(READY), "/v1/chat/completions", PROMPT)
    finally:
        RequestContext.end(token)
    assert context.prefix == (32, 0)
