"""HTTP-time limits: the lockout (repeated wrong tokens from one client), and a body read no
further than its limit."""

from __future__ import annotations

from omnia_infer.gateway.api.policy.limits import (
    BLOCK_SECONDS,
    MAX_FAILURES,
    SWEEP_ABOVE,
    WINDOW_SECONDS,
    CappedBody,
    Lockout,
)


def test_a_client_is_blocked_after_repeated_failures():
    now = [0.0]
    lock = Lockout(clock=lambda: now[0])
    for _ in range(MAX_FAILURES - 1):
        lock.failed("203.0.113.4")
    assert lock.blocked("203.0.113.4") == 0
    lock.failed("203.0.113.4")
    assert lock.blocked("203.0.113.4") > 0
    assert lock.blocked("203.0.113.8") == 0, "one client's failures must not block another"
    now[0] += BLOCK_SECONDS + 1
    assert lock.blocked("203.0.113.4") == 0


def test_success_clears_the_count():
    lock = Lockout(clock=lambda: 0.0)
    for _ in range(MAX_FAILURES - 1):
        lock.failed("c")
    lock.succeeded("c")
    lock.failed("c")
    assert lock.blocked("c") == 0


def test_clients_whose_failures_have_aged_out_are_forgotten():
    """On a public URL, one entry for every address that ever guessed would grow for good."""
    now = [0.0]
    lockout = Lockout(clock=lambda: now[0])
    for i in range(SWEEP_ABOVE + 1):
        lockout.failed(f"10.0.{i // 256}.{i % 256}")

    now[0] = WINDOW_SECONDS + BLOCK_SECONDS + 1
    lockout.failed("192.0.2.1")

    assert set(lockout._failures) == {"192.0.2.1"}
    assert lockout._blocked_until == {}


def test_a_sweep_keeps_a_block_that_has_not_run_out():
    now = [0.0]
    lockout = Lockout(clock=lambda: now[0])
    for _ in range(MAX_FAILURES):
        lockout.failed("203.0.113.9")
    for i in range(SWEEP_ABOVE + 1):
        lockout.failed(f"10.1.{i // 256}.{i % 256}")

    now[0] = WINDOW_SECONDS + 1  # every failure has aged out; the block has not
    lockout.failed("198.51.100.7")

    assert lockout.blocked("203.0.113.9") > 0


class _Request:
    def __init__(self, chunks, length=None):
        self.headers = {"content-length": str(length)} if length is not None else {}
        self.chunks = chunks
        self.read = 0

    async def stream(self):
        for chunk in self.chunks:
            self.read += 1
            yield chunk


class TestTheCap:
    async def test_a_declared_length_over_it_reads_nothing(self):
        request = _Request([b"x" * 10], length=11)
        assert await CappedBody(limit=10).read(request) is None and request.read == 0

    async def test_an_undeclared_body_is_read_no_further_than_the_cap(self):
        request = _Request([b"x" * 6, b"x" * 6, b"x" * 6])
        assert await CappedBody(limit=10).read(request) is None and request.read == 2

    async def test_a_body_within_it_is_whole(self):
        assert await CappedBody(limit=10).read(_Request([b"ab", b"cd"])) == b"abcd"
