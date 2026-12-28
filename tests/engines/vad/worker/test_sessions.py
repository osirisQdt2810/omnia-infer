"""``ActivitySessions``: each listen's windows in order and without a gap, and its own state.
(What a session is, and what is refused: ``tests/engines/worker/test_live_sessions.py``.)"""

from __future__ import annotations

import pytest

numpy = pytest.importorskip("numpy")

from omnia_infer.core.multipart_form import MultipartForm  # noqa: E402
from omnia_infer.engines.vad.worker.sessions import ActivitySessions  # noqa: E402
from omnia_infer.engines.worker.server import RequestError  # noqa: E402

QUIET, LOUD = bytes(1024), (numpy.full(512, 8000, "<i2")).tobytes()


def _call(sessions, op, session="a", pcm=b"", **fields):
    return sessions.handle(MultipartForm(
        {"op": [op], "session": [session], **{k: [str(v)] for k, v in fields.items()}},
        {"file": pcm} if pcm else {}))


def test_a_listen_answers_each_window_once_in_order(detector):
    sessions = ActivitySessions(detector)
    assert _call(sessions, "open", sample_rate=16000) == {
        "session": "a", "model": "fake", "detector": "fake", "window_ms": 32.0, "delay_ms": 0.0}

    assert _call(sessions, "feed", pcm=QUIET[:600]) == {
        "session": "a", "first": 0, "probabilities": []}
    rest = _call(sessions, "feed", pcm=QUIET[600:] + LOUD + LOUD[:200])
    assert (rest["first"], rest["probabilities"]) == (0, [0.0, 1.0])
    last = _call(sessions, "feed", pcm=LOUD[200:])
    assert (last["first"], last["probabilities"]) == (2, [1.0])


def test_two_listens_have_a_state_each(detector):
    sessions = ActivitySessions(detector)
    _call(sessions, "open", "a")
    _call(sessions, "open", "b")
    _call(sessions, "feed", "a", LOUD * 3)
    _call(sessions, "feed", "b", QUIET)
    assert [state.windows for state in detector.states] == [3, 1]


def test_a_device_s_rate_is_resampled(detector):
    sessions = ActivitySessions(detector)
    assert 0 < _call(sessions, "open", sample_rate=48000)["delay_ms"] < 1
    reply = _call(sessions, "feed", pcm=bytes(48000 * 2))
    assert len(reply["probabilities"]) in (30, 31)


def test_it_follows_so_many_recordings_and_no_more(detector):
    sessions = ActivitySessions(detector)
    for n in range(sessions.max_open):
        _call(sessions, "open", f"s{n}")
    with pytest.raises(RequestError, match="this model already follows 32 recordings"):
        _call(sessions, "open", "more")
