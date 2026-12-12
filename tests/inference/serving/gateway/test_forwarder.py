"""``BrokeredForwarder``: a gateway worker's Forwarder. What it reads of a request and when, when
it tokenises, how each ticket is released, how it resends, and how a model the supervisor has
no pool of is ensured and asked once more."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import httpx
import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.telemetry import MetricRegistry, RequestContext
from omnia_infer.inference.serving.gateway.channel import NotRegistered, RemoteFailure
from omnia_infer.inference.serving.gateway.forwarder import BrokeredForwarder, GrantHandle
from omnia_infer.inference.serving.gateway.messages import (
    Admitted,
    Ensured,
    Failure,
    Outcome,
    PromptInput,
)
from omnia_infer.inference.serving.gateway.sender import NotDelivered
from omnia_infer.inference.serving.metrics import ServingMetrics
from omnia_infer.inference.serving.replicas.fairness import Flow
from omnia_infer.inference.serving.replicas.request_queue import LoadTimeout, QueueFull
from omnia_infer.inference.serving.routing.table.routes import (
    AdmissionLimits,
    ModelRoutes,
    RouteProfile,
    RouteReplica,
    RouteState,
    RouteTableSnapshot,
)
from omnia_infer.inference.serving.routing.table.source import RecordedRouteTableSource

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


class Sender:
    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.sent: list = []
        self.tokenized: list = []

    async def send(self, grant, model, method, path, body, headers):
        self.sent.append((grant.key, model, path))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def post(self, base_url, path, body, headers):
        self.tokenized.append((base_url, path))
        return httpx.Response(200, json={"tokens": list(range(80))})


def _forwarder(channel, table, sender, **kwargs) -> BrokeredForwarder:
    return BrokeredForwarder(channel, table, sender, ServingMetrics(MetricRegistry()),
                             load_wait_seconds=lambda ref: 300.0, **kwargs)


def _reply(content_type: str = "application/json") -> httpx.Response:
    return httpx.Response(200, headers={"content-type": content_type}, content=b"{}")


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(BrokeredForwarder, "resend_pause_seconds", 0.001)


@pytest.mark.parametrize("table, read", [
    (_table(READY), True), (_table(READY, profile=False), False), (_table(), False),
], ids=["profile-and-replica", "no-profile", "no-replica"])
async def test_the_body_is_read_only_where_one_process_reads_it(table, read):
    channel = Channel(GRANT)
    await _forwarder(channel, table, Sender(_reply())).forward(REF, "POST", "/v1/chat/completions",
                                                              PROMPT, {})
    [admit] = channel.admits
    assert (admit.digest is not None) is read
    assert (admit.model, admit.mode, admit.wait_seconds) == ("m", "gpu", 0.0)
    if read:
        assert len(admit.digest.chunks) == 2


async def test_the_flow_and_the_request_id_travel():
    channel = Channel(GRANT)
    context, token = RequestContext.begin("req-7")
    try:
        await _forwarder(channel, _table(), Sender(_reply())).forward(
            REF, "POST", "/x", b"{}", {}, flow=Flow("team-a", 2.0, 0))
    finally:
        RequestContext.end(token)
    [admit] = channel.admits
    assert admit.request_id == "req-7" and admit.flow.flow() == Flow("team-a", 2.0, 0)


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
    channel, sender = Channel(GRANT), Sender(_reply())
    await _forwarder(channel, _table(*replicas), sender).forward(
        REF, "POST", "/v1/chat/completions", PROMPT, {})
    [admit] = channel.admits
    assert sender.tokenized == [] and admit.digest.blocks == ()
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
    await _forwarder(channel, _table(LIVE), Sender(_reply())).forward(
        REF, "POST", "/v1/completions", body, {})
    assert channel.admits[0].prompt is None


async def test_token_ids_go_with_the_admit_too():
    channel = Channel(GRANT)
    await _forwarder(channel, _table(LIVE), Sender(_reply())).forward(
        REF, "POST", "/v1/completions", b'{"prompt": [1, 2, 3]}', {})
    assert channel.admits[0].prompt is not None


def test_a_prompt_whose_encoding_would_overflow_the_envelope_is_not_sent():
    escaped = ("\u0001" * (600 * 1024)).encode()  # 600 KiB of control characters: 3.5 MiB
    assert PromptInput.of("/v1/completions", escaped) is None
    assert PromptInput.of("/v1/completions", b"a" * (900 * 1024)) is not None


async def test_a_whole_reply_is_released_done_and_a_stream_streaming_until_it_ends():
    channel = Channel(GRANT, GRANT)
    admitted = []
    forwarder = _forwarder(channel, _table(), Sender(_reply(), _reply("text/event-stream")),
                           on_admit=admitted.append)
    _response, handle = await forwarder.forward(REF, "POST", "/x", b"{}", {})
    handle.finish_stream()  # a whole reply: nothing to tell
    _response, stream = await forwarder.forward(REF, "POST", "/x", b"{}", {})
    assert isinstance(stream, GrantHandle)
    assert channel.released == [(9, Outcome.DONE), (9, Outcome.STREAMING)]
    stream.finish_stream()
    stream.finish_stream()
    assert channel.ended == [9] and len(admitted) == 2
    assert all(a < 0 for a in admitted)  # its 0.25 s wait at the supervisor is not overhead


async def test_a_failed_send_is_released_failed_and_raised():
    channel = Channel(GRANT)
    with pytest.raises(httpx.ReadTimeout):
        await _forwarder(channel, _table(), Sender(httpx.ReadTimeout("slow"))).forward(
            REF, "POST", "/x", b"{}", {})
    assert channel.released == [(9, Outcome.FAILED)]


async def test_without_resend_an_undelivered_request_raises_what_refused_it():
    channel = Channel(GRANT)
    undelivered = NotDelivered("m#1 refused it")
    undelivered.__cause__ = httpx.ConnectError("refused")
    with pytest.raises(httpx.ConnectError):
        await _forwarder(channel, _table(), Sender(undelivered)).forward(REF, "POST", "/x",
                                                                         b"{}", {})
    assert channel.released == [(9, Outcome.UNSENT)]


async def test_with_resend_it_is_admitted_and_sent_again_within_the_wait():
    grant = Admitted(1, 9, "m#1/1", "https://n.example:1", True, resend_unsent=True)
    channel = Channel(grant, Admitted(2, 10, "m#2/1", "http://127.0.0.1:2",
                                      resend_unsent=True))
    sender = Sender(NotDelivered("m#1 refused it", unreachable=True), _reply())
    await _forwarder(channel, _table(), sender).forward(REF, "POST", "/x", b"{}", {})
    assert channel.released == [(9, Outcome.UNREACHABLE), (10, Outcome.DONE)]
    first, second = channel.admits
    assert first.wait_seconds == 0.0 and 0 < second.wait_seconds <= 300.0


async def test_resends_past_the_wait_are_a_load_timeout():
    grant = Admitted(1, 9, "m#1/1", "http://127.0.0.1:1", resend_unsent=True)
    channel = Channel(*[grant] * 3)
    forwarder = BrokeredForwarder(channel, _table(), Sender(*[NotDelivered("m#1 refused it")] * 3),
                                  ServingMetrics(MetricRegistry()),
                                  load_wait_seconds=lambda ref: 0.0)
    with pytest.raises(LoadTimeout, match="'m' could not take the request within 0s"):
        await forwarder.forward(REF, "POST", "/x", b"{}", {})


async def test_a_model_not_registered_is_ensured_and_asked_once_more():
    channel = Channel(NotRegistered("m"), GRANT)
    await _forwarder(channel, _table(), Sender(_reply())).forward(REF, "POST", "/x", b"{}", {})
    assert channel.ensures == 1 and len(channel.admits) == 2
    channel = Channel(NotRegistered("m"), NotRegistered("m"))
    with pytest.raises(KeyError):
        await _forwarder(channel, _table(), Sender()).forward(REF, "POST", "/x", b"{}", {})
    failing = Channel(NotRegistered("m"), ensured=Ensured(1, Failure("not_configured", "no",
                                                                       500)))
    with pytest.raises(RemoteFailure):
        await _forwarder(failing, _table(), Sender()).forward(REF, "POST", "/x", b"{}", {})


async def test_a_refusal_is_raised_as_it_came():
    with pytest.raises(QueueFull, match="full"):
        await _forwarder(Channel(QueueFull("full")), _table(), Sender()).forward(
            REF, "POST", "/x", b"{}", {})


async def test_the_predicted_tokens_are_noted_on_the_request():
    grant = Admitted(1, 9, "m#1/1", "http://127.0.0.1:1", predicted_tokens=32)
    context, token = RequestContext.begin(None)
    try:
        await _forwarder(Channel(grant), _table(READY), Sender(_reply())).forward(
            REF, "POST", "/v1/chat/completions", PROMPT, {})
    finally:
        RequestContext.end(token)
    assert context.prefix == (32, 0)
