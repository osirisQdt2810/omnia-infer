"""``TranscriptionFront``: which question each of the three routes asks, and in what form its answer
comes back."""

from __future__ import annotations

import json

import httpx
import pytest

from omnia_infer.engines.stt.worker.base import Scores
from omnia_infer.engines.stt.worker.transcription import CandidateScore
from omnia_infer.engines.worker.server import RequestError
from tests.engines.stt.recognisers import FakeRecogniser


class Scorer(FakeRecogniser):
    scores = True

    def score(self, samples, request):
        return Scores("en", tuple(CandidateScore(c, -1.0, 1) for c in request.candidates))


def _ask(front, route, file=b"\0\0", **fields):
    request = httpx.Request("POST", "http://x/", data=fields,
                            files={"file": ("a.wav", file, "audio/wav")})
    return front.handle("POST", f"/v1/audio/{route}",
                        {"content-type": request.headers["content-type"]}, request.read())


def test_a_recording_is_transcribed():
    front = FakeRecogniser().front()
    status, payload, kind = _ask(front, "transcriptions", language="en")
    assert (status, kind, json.loads(payload)["text"]) == (200, "application/json", "Hello.")
    assert _ask(front, "transcriptions", response_format="text") == (
        200, b"Hello.", "text/plain; charset=utf-8")


def test_candidates_are_scored():
    status, payload, kind = _ask(Scorer().front(), "score", candidates=["pounce", "pounds"])
    assert (status, kind) == (200, "application/json")
    assert [row["text"] for row in json.loads(payload)["scores"]] == ["pounce", "pounds"]


def test_a_live_call_goes_to_the_open_streams():
    pytest.importorskip("numpy")
    front = FakeRecogniser(streaming="redecode").front()
    opened = json.loads(_ask(front, "stream", op="open", session="s1")[1])
    assert opened == {"session": "s1", "streamer": "RedecodeStreamer", "audio_seconds": 0.0}
    assert front.sessions.open_count == 1 and front.sessions.choice == "redecode"
    assert front.sessions.decoding is front.transcriber.lock


def test_another_route_and_a_body_that_is_no_form_are_refused():
    front = FakeRecogniser().front()
    with pytest.raises(RequestError, match="no route"):
        _ask(front, "speech")
    with pytest.raises(RequestError, match="multipart/form-data"):
        front.handle("POST", "/v1/audio/transcriptions", {}, b"RIFF")
