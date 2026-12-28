"""``Dispatch``: a place asked for, the request sent there, the place given back with what became of
it, once each; and a request that never reached its engine asked for and sent again within its
model's wait, where its grant allows it."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.contracts.admission.flow import Flow
from omnia_infer.core.contracts.admission.grant import Admission, Grant, Outcome, Target
from omnia_infer.core.contracts.admission.refusals import LoadTimeout, QueueFull
from omnia_infer.core.telemetry import RequestContext
from omnia_infer.gateway.pipeline.exchange import Exchange, UpstreamCall
from omnia_infer.gateway.pipeline.stages.dispatch import Dispatch

REF = ModelRef("m", Mode.GPU)


class Place(Grant):
    def __init__(self, answer: Any, *, resend: bool = False, proxied: bool = False) -> None:
        def answered(_request):
            if isinstance(answer, BaseException):
                raise answer
            return answer

        self.key, self.resend_unsent = "m#1/1", resend
        self.target = Target("http://127.0.0.1:9", httpx.AsyncClient(
            transport=httpx.MockTransport(answered)), proxied)
        self.settled: list[Outcome] = []

    def settle(self, outcome):
        self.settled.append(outcome)

    def stream_ended(self):
        raise AssertionError("the relay says so, not the dispatch")


class Places(Admission):
    """Gives ``places`` out one after the other (an exception is raised)."""

    def __init__(self, *places: Any, wait: float = 300.0) -> None:
        self.places, self.wait, self.asked = list(places), wait, []

    async def admit(self, ask):
        self.asked.append(ask)
        place = self.places.pop(0)
        if isinstance(place, BaseException):
            raise place
        return place

    def wait_seconds(self, ref):
        return self.wait


def _reply(content_type: str = "application/json") -> httpx.Response:
    return httpx.Response(200, headers={"content-type": content_type}, content=b"{}")


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(Dispatch, "resend_pause_seconds", 0.001)


@pytest.mark.parametrize("content_type, outcome", [
    ("application/json", Outcome.DONE), ("text/event-stream; charset=utf-8", Outcome.STREAMING)])
async def test_the_place_is_told_what_came_back(content_type, outcome):
    place = Place(_reply(content_type))
    places = Places(place)
    exchange = Exchange(UpstreamCall("text", "POST", "/x", b"{}", {"a": "b"}),
                        RequestContext("r-1"), Flow("team-a"))
    exchange.ref = REF
    forwarded = await Dispatch(places)(exchange)
    assert forwarded.response.request.headers["x-request-id"] == "r-1"
    assert forwarded.grant is place and place.settled == [outcome]
    [ask] = places.asked
    assert (ask.ref, ask.path, ask.body, ask.headers, ask.flow, ask.wait_seconds) == (
        REF, "/x", b"{}", {"a": "b"}, Flow("team-a"), 0.0)


async def test_a_refusal_is_raised_as_it_came():
    with pytest.raises(QueueFull, match="full"):
        await Dispatch(Places(QueueFull("full"))).forward(REF, "POST", "/x", b"", {})


@pytest.mark.parametrize("resend", [True, False])
@pytest.mark.parametrize("error", [
    httpx.WriteError("reset mid-request"), httpx.WriteTimeout("slow to take it"),
    httpx.ReadError("reset mid-reply"), httpx.ReadTimeout("slow"),
    httpx.RemoteProtocolError("closed")])
async def test_a_request_the_engine_may_have_read_is_never_sent_again(error, resend):
    place = Place(error, resend=resend)
    with pytest.raises(type(error)):
        await Dispatch(Places(place, Place(_reply()))).forward(REF, "POST", "/x", b"{}", {})
    assert place.settled == [Outcome.FAILED]


async def test_a_client_that_leaves_gives_its_place_back():
    place, never = Place(_reply()), asyncio.Event()

    async def held(_request):
        await never.wait()

    place.target = Target("http://127.0.0.1:9", httpx.AsyncClient(
        transport=httpx.MockTransport(held)))
    asking = asyncio.ensure_future(Dispatch(Places(place)).forward(REF, "POST", "/x", b"", {}))
    await asyncio.sleep(0.01)
    asking.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asking
    assert place.settled == [Outcome.FAILED]


async def test_without_leave_to_send_again_it_raises_what_refused_it():
    place = Place(httpx.ConnectError("refused"))
    with pytest.raises(httpx.ConnectError):
        await Dispatch(Places(place)).forward(REF, "POST", "/x", b"{}", {})
    assert place.settled == [Outcome.UNSENT]


async def test_with_it_another_place_is_asked_for_within_the_wait():
    lost = Place(httpx.ConnectError("no route"), resend=True, proxied=True)
    refused = Place(httpx.ConnectError("refused"), resend=True)
    served = Place(_reply(), resend=True)
    places = Places(lost, refused, served)
    _response, grant = await Dispatch(places).forward(REF, "POST", "/x", b"{}", {})
    assert grant is served
    assert (lost.settled, refused.settled, served.settled) == (
        [Outcome.UNREACHABLE], [Outcome.UNSENT], [Outcome.DONE])
    first, second, third = (ask.wait_seconds for ask in places.asked)
    assert first == 0.0 and 0 < third < second < 300.0


async def test_past_the_wait_it_is_a_load_timeout():
    places = Places(Place(httpx.ConnectError("refused"), resend=True), wait=0.0)
    with pytest.raises(LoadTimeout, match="'m' could not take the request within 0s: m#1 refused "
                                          "it: ConnectError"):
        await Dispatch(places).forward(REF, "POST", "/x", b"{}", {})
