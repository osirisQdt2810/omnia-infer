"""``ActivitySessions``: each listen's windows in order and without a gap, its own state, and
what is refused."""

from __future__ import annotations

import pytest

numpy = pytest.importorskip("numpy")

from omnia_infer.core.multipart_form import MultipartForm  # noqa: E402
from omnia_infer.engines.vad.worker.sessions import (  # noqa: E402
    IDLE_SECONDS,
    MAX_SESSIONS,
    ActivitySessions,
    RequestError,
)

QUIET, LOUD = bytes(1024), (numpy.full(512, 8000, "<i2")).tobytes()


class _Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


def _call(sessions, op, session="a", pcm=b"", **fields):
    return sessions.handle(MultipartForm(
        {"op": [op], "session": [session], **{k: [str(v)] for k, v in fields.items()}},
        {"file": pcm} if pcm else {}))


def test_a_listen_answers_each_window_once_in_order(detector):
    sessions = ActivitySessions("silero-vad", detector)
    opened = _call(sessions, "open", sample_rate=16000)
    assert (opened["window_ms"], opened["delay_ms"], opened["detector"]) == (32.0, 0.0, "fake")

    assert _call(sessions, "feed", pcm=QUIET[:600]) == {
        "session": "a", "first": 0, "probabilities": []}
    rest = _call(sessions, "feed", pcm=QUIET[600:] + LOUD + LOUD[:200])
    assert (rest["first"], rest["probabilities"]) == (0, [0.0, 1.0])
    last = _call(sessions, "feed", pcm=LOUD[200:])
    assert (last["first"], last["probabilities"]) == (2, [1.0])


def test_two_listens_have_a_state_each(detector):
    sessions = ActivitySessions("m", detector)
    _call(sessions, "open", "a")
    _call(sessions, "open", "b")
    _call(sessions, "feed", "a", LOUD * 3)
    _call(sessions, "feed", "b", QUIET)
    assert [state.windows for state in detector.states] == [3, 1]


def test_a_device_s_rate_is_resampled(detector):
    sessions = ActivitySessions("m", detector)
    assert 0 < _call(sessions, "open", sample_rate=48000)["delay_ms"] < 1
    reply = _call(sessions, "feed", pcm=bytes(48000 * 2))
    assert len(reply["probabilities"]) in (30, 31)


def test_cancel_and_a_silent_minute_close_a_listen(detector):
    clock = _Clock()
    sessions = ActivitySessions("m", detector, clock=clock)
    _call(sessions, "open", "a")
    _call(sessions, "open", "b")
    assert _call(sessions, "cancel", "a")["closed"] is True and sessions.open_count == 1
    clock.now = IDLE_SECONDS + 1
    _call(sessions, "open", "c")
    assert sessions.open_count == 1
    with pytest.raises(RequestError, match="no open listen 'b'"):
        _call(sessions, "feed", "b", QUIET)


@pytest.mark.parametrize("op, fields, reason", [
    ("sing", {}, "op must be"),
    ("open", {"session": ""}, "names its session"),
    ("open", {"sample_rate": "fast"}, "whole number"),
    ("open", {"sample_rate": 4000}, "8000 to 96000"),
    ("feed", {}, "no open listen"),
])
def test_a_bad_call_is_refused(detector, op, fields, reason):
    with pytest.raises(RequestError, match=reason):
        _call(ActivitySessions("m", detector), op, **fields)


def test_odd_bytes_a_second_open_and_too_many_listens_are_refused(detector):
    sessions = ActivitySessions("m", detector)
    _call(sessions, "open", "a")
    with pytest.raises(RequestError, match="even number"):
        _call(sessions, "feed", "a", b"\x01")
    with pytest.raises(RequestError, match="already open"):
        _call(sessions, "open", "a")
    for n in range(MAX_SESSIONS - 1):
        _call(sessions, "open", f"s{n}")
    with pytest.raises(RequestError, match="already follows"):
        _call(sessions, "open", "more")
