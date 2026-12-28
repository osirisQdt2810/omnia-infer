"""``HotFrames``: the per-request frames written byte for byte as ``Frame.dumps`` writes them
and read as ``Frame.loads`` reads them (seeded, 500 random messages of each kind, plus every
golden file); anything the hand reader does not take (lowerCamelCase, numbers as strings, an
unknown field, a null, an error) goes through ``Frame.loads``, unchanged."""

from __future__ import annotations

import json
import random

import pytest

from omnia_infer.core.contracts.admission.grant import Outcome
from omnia_infer.core.contracts.gateway.frames import HotFrames
from omnia_infer.core.contracts.gateway.messages import (
    Admit,
    Admitted,
    FlowTerms,
    Frame,
    Ping,
    PromptInput,
    Release,
    StreamEnded,
)
from omnia_infer.core.contracts.routing.digest import RouteDigest
from omnia_infer.core.contracts.wire import WireError
from tests.contracts.test_gateway_golden import CANONICAL

CASES = 500
TEXTS = ["", "m", "qwen3-4b", "café ☕", "a\"b\\c", "\u0000\n", "ü" * 40]


def _text(rng):
    return rng.choice(TEXTS)


def _uint(rng):
    return rng.choice([0, 1, 7, 4294967295, rng.randrange(1 << 32)])


def _float(rng):
    return rng.choice([0.0, 0.25, 120.0, 1e-9, 3.5e7, rng.random()])


def _message(rng):
    kind = rng.choice(["admit", "admitted", "release", "stream_ended"])
    if kind == "admit":
        digest = rng.choice([None, RouteDigest(), RouteDigest(
            tuple(f"{rng.randrange(1 << 64):016x}" for _ in range(rng.randint(0, 3))),
            _text(rng), tuple(f"{rng.randrange(1 << 64):016x}" for _ in range(rng.randint(0, 3))),
            _uint(rng), _uint(rng))])
        flow = rng.choice([None, FlowTerms(), FlowTerms(_text(rng), _float(rng), _uint(rng))])
        prompt = rng.choice([None, PromptInput(), PromptInput(_text(rng), _text(rng))])
        return Admit(_uint(rng), _text(rng), _text(rng), _text(rng), digest, flow,
                     _float(rng), prompt)
    if kind == "admitted":
        headers = rng.choice([{}, {"X-Omnia-Node": "n", "a": "ü"}])
        return Admitted(_uint(rng), _uint(rng), _text(rng), _text(rng), rng.random() < 0.5,
                        headers, rng.choice([None, 0, _uint(rng)]), rng.random() < 0.5,
                        _float(rng))
    if kind == "release":
        return Release(_uint(rng), rng.choice(list(Outcome)))
    return StreamEnded(_uint(rng))


def test_random_frames_are_written_and_read_exactly_as_the_general_codec():
    rng = random.Random("hot-frames")
    for _ in range(CASES * 4):
        message = _message(rng)
        expected = Frame.of(message).dumps()
        assert HotFrames.dumps(message) == expected
        assert HotFrames.body(expected) == Frame.loads(expected).body == message


@pytest.mark.parametrize("name", sorted(n for n in CANONICAL
                                        if type(CANONICAL[n]) in Frame.MEMBERS))
def test_every_golden_member_travels_alike(name):
    message = CANONICAL[name]
    payload = Frame.of(message).dumps()
    assert HotFrames.dumps(message) == payload
    assert HotFrames.body(payload) == message


def test_an_admit_with_its_prompt_is_written_alike():
    admit = Admit(3, "m", "gpu", "r", RouteDigest(("00000000000000ff",)), None, 0.0,
                  PromptInput("/v1/chat/completions", '{"messages": []}'))
    assert HotFrames.dumps(admit) == Frame.of(admit).dumps()


@pytest.mark.parametrize("payload", [
    b'{"admit": {"requestId": "r", "call": 1}}',
    b'{"admit": {"call": "7"}}',
    b'{"admit": {"call": 1, "wait_seconds": 2}}',
    b'{"admit": {"call": 1, "future": true}}',
    b'{"admit": {"call": 1, "model": null}}',
    b'{"admit": {"digest": {"blockTokens": 16}}}',
    b'{"release": {"ticket": 1, "outcome": 2}}',
    b'{"release": {"ticket": 1, "outcome": "OUTCOME_LATER"}}',
    b'{"streamEnded": {"ticket": 4}}',
    b'{"admitted": {"call": 1, "predicted_tokens": 2.0}}',
    b'{"ping": {"seq": 3}}',
    b'{"admit": {}, "release": null}',
])
def test_what_it_does_not_take_is_read_by_the_general_codec(payload):
    assert HotFrames.body(payload) == Frame.loads(payload).body


@pytest.mark.parametrize("payload", [b"not json", b"[1]", b'{"admit": {"call": -1}}',
                                     b'{"admit": {}, "release": {}}'])
def test_an_invalid_frame_raises_as_the_general_codec(payload):
    with pytest.raises(WireError):
        Frame.loads(payload)
    with pytest.raises(WireError):
        HotFrames.body(payload)


def test_a_value_the_writer_cannot_take_is_left_to_the_general_codec():
    assert HotFrames.dumps(Admit(call=1, wait_seconds=2)) == Frame.of(
        Admit(call=1, wait_seconds=2)).dumps()
    assert HotFrames.dumps(Ping(3)) == Frame.of(Ping(3)).dumps()
    with pytest.raises(WireError):
        HotFrames.dumps(Admit(call=-1))
    with pytest.raises(WireError):
        HotFrames.dumps(Admit(wait_seconds=float("nan")))
    assert json.loads(HotFrames.dumps(Release(1, Outcome.DONE))) == {
        "release": {"outcome": "OUTCOME_DONE", "ticket": 1}}
