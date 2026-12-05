"""A body read no further than its limit."""

from __future__ import annotations

from omnia_infer.forms import CappedBody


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
