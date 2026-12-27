"""``LiveSessions``: every call finds its own session, one call of a session at a time; what is
refused; and what becomes of a session nobody calls any more."""

from __future__ import annotations

import dataclasses
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as StillRunning  # 3.10: not the built-in one

import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.worker.live_sessions import LiveSession, LiveSessions
from omnia_infer.engines.worker.server import RequestError


@dataclasses.dataclass
class Tally(LiveSession):
    rate: int
    heard: list = dataclasses.field(default_factory=list)


class Tallies(LiveSessions[Tally]):
    noun, max_open, steps, idle_seconds = "tally", 3, ("feed", "finish"), 60.0
    when_full = f"no more than {max_open}"

    def __init__(self) -> None:
        self.now = 0.0
        super().__init__(clock=lambda: self.now)
        self.released: list[str] = []
        #: A feed of b"wait" runs until ``go`` is set, and says so in ``running``.
        self.running, self.go = threading.Event(), threading.Event()

    def begin(self, form):
        tally = Tally(self.rate(form, 16000))
        return tally, {"rate": tally.rate}

    def feed(self, tally, form):
        chunk = self.chunk(form)
        if chunk == b"wait":
            self.running.set()
            assert self.go.wait(10)
        tally.heard.append(chunk)
        return {"heard": len(tally.heard)}

    def finish(self, tally, form):
        self.feed(tally, form)
        self.close(tally)
        return {"all": b"".join(tally.heard)}

    def release(self, tally):
        self.released.append(tally.name)
        if tally.name == "stuck":
            raise OSError("it does not let go")


def ask(tallies, op, session="a", file=b"", **fields):
    return tallies.handle(MultipartForm(
        {"op": [op], "session": [session], **{k: [str(v)] for k, v in fields.items()}},
        {"file": file} if file else {}))


@pytest.fixture
def tallies():
    return Tallies()


def test_each_call_finds_the_session_it_names(tallies):
    assert ask(tallies, "open", "a", sample_rate=48000) == {"session": "a", "rate": 48000}
    assert ask(tallies, "open", "b") == {"session": "b", "rate": 16000}
    assert ask(tallies, "feed", "a", b"12") == {"session": "a", "heard": 1}
    assert ask(tallies, "", " a ", b"34") == {"session": "a", "heard": 2}  # unsaid: a chunk
    assert ask(tallies, "feed", "b") == {"session": "b", "heard": 1}
    assert ask(tallies, "finish", "a", b"56") == {"session": "a", "all": b"123456"}
    assert ask(tallies, "cancel", "b") == {"session": "b", "closed": True}
    assert tallies.open_count == 0 and tallies.released == ["a", "b"]


@pytest.mark.parametrize("op, fields, said", [
    ("sing", {}, "op must be one of open, feed, finish, cancel, not 'sing'"),
    ("feed", {"session": " "}, "a tally call names its session (1 to 64 characters)"),
    ("open", {"session": "x" * 65}, "a tally call names its session (1 to 64 characters)"),
    ("open", {"session": "a"}, "the tally 'a' is already open"),
    ("feed", {"session": "gone"}, "no open tally 'gone' (it ended, or this model restarted)"),
    ("cancel", {"session": "gone"}, "no open tally 'gone' (it ended, or this model restarted)"),
    ("feed", {"file": b"1"}, "the audio is 16-bit PCM: an even number of bytes"),
    ("open", {"session": "c", "sample_rate": "fast"}, "sample_rate must be a whole number of Hz"),
    ("open", {"session": "c", "sample_rate": 4000}, "sample_rate must be 8000 to 96000 Hz")])
def test_a_call_it_cannot_serve_is_refused_and_says_why(tallies, op, fields, said):
    ask(tallies, "open", "a")
    with pytest.raises(RequestError) as refused:
        ask(tallies, op, **fields)
    assert str(refused.value) == said
    assert tallies.open_count == 1  # what was open stays, and nothing else came


def test_only_so_many_are_open_at_once(tallies):
    for name in "abc":
        ask(tallies, "open", name)
    with pytest.raises(RequestError, match="no more than 3"):
        ask(tallies, "open", "d")
    ask(tallies, "cancel", "b")
    ask(tallies, "open", "d")


def test_a_last_chunk_that_is_refused_ends_nothing(tallies):
    ask(tallies, "open")
    with pytest.raises(RequestError, match="even number"):
        ask(tallies, "finish", file=b"123")
    assert ask(tallies, "finish", file=b"12")["all"] == b"12"


def test_one_nobody_calls_is_closed_by_the_next_call_of_any(tallies):
    ask(tallies, "open", "old")
    ask(tallies, "open", "kept")
    tallies.now = 60.0
    ask(tallies, "feed", "kept")
    assert tallies.open_count == 2  # a minute, not more
    tallies.now = 60.1
    ask(tallies, "feed", "kept")
    assert tallies.open_count == 1 and tallies.released == ["old"]


def test_a_session_that_does_not_let_go_stops_nobody(tallies, capsys):
    ask(tallies, "open", "stuck")
    assert ask(tallies, "cancel", "stuck")["closed"] and tallies.open_count == 0
    assert "closing the tally 'stuck' failed: it does not let go" in capsys.readouterr().err


def test_sessions_do_not_wait_for_each_other_and_calls_of_one_do(tallies):
    ask(tallies, "open", "slow")
    ask(tallies, "open", "quick")
    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(ask, tallies, "feed", "slow", b"wait")
        assert tallies.running.wait(10)
        assert ask(tallies, "feed", "quick") == {"session": "quick", "heard": 1}

        second = pool.submit(ask, tallies, "feed", "slow", b"next")
        with pytest.raises(StillRunning):
            second.result(0.1)
        tallies.now = 1000.0  # a call that runs is no silence, however long it takes
        ask(tallies, "open", "new")
        assert tallies.released == ["quick"]

        tallies.go.set()
        assert (first.result(10)["heard"], second.result(10)["heard"]) == (1, 2)


def test_a_call_that_waited_for_a_session_s_last_one_is_refused(tallies):
    ask(tallies, "open")
    with ThreadPoolExecutor(2) as pool:
        last = pool.submit(ask, tallies, "finish", "a", b"wait")
        assert tallies.running.wait(10)
        late = pool.submit(ask, tallies, "cancel")
        with pytest.raises(StillRunning):
            late.result(0.1)
        tallies.go.set()
        assert last.result(10)["all"] == b"wait"
        with pytest.raises(RequestError, match="no open tally 'a'"):
            late.result(10)
    assert tallies.released == ["a"]
