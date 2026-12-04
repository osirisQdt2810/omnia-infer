"""Downloading a pinned file: its size and digest, or nothing left behind. No network: every
response comes from an httpx MockTransport."""

from __future__ import annotations

import hashlib
import io
import json

import httpx
import pytest

from omnia_llm.managed.builds import PinnedAsset
from omnia_llm.managed.fetch import FetchError, JsonLines, PinnedFetch

BODY = b"gguf" * 300_000  # 1.2 MB: more than one chunk
URL = "https://example.invalid/files/model.gguf"


def pin(body=BODY, size=None, sha256=None):
    return PinnedAsset(URL, len(body) if size is None else size,
                       sha256 or hashlib.sha256(body).hexdigest())


def fetcher(body=BODY, status=200, requests=None):
    def respond(request):
        if requests is not None:
            requests.append(request)
        return httpx.Response(status, content=body)

    return PinnedFetch(httpx.Client(transport=httpx.MockTransport(respond)))


def _quiet(done, total):
    pass


class TestThePin:
    def test_the_pinned_file_lands_in_place(self, tmp_path):
        dest = fetcher().fetch(pin(), tmp_path / "m.gguf", _quiet)
        assert dest.read_bytes() == BODY

    def test_another_digest_leaves_nothing(self, tmp_path):
        with pytest.raises(FetchError, match="not the pinned file"):
            fetcher().fetch(pin(sha256="0" * 64), tmp_path / "m.gguf", _quiet)
        assert list(tmp_path.iterdir()) == []

    def test_a_file_larger_than_its_pin_is_cut_off(self, tmp_path):
        with pytest.raises(FetchError, match="larger than"):
            fetcher().fetch(pin(size=1000), tmp_path / "m.gguf", _quiet)
        assert list(tmp_path.iterdir()) == []

    def test_a_short_file_is_refused(self, tmp_path):
        with pytest.raises(FetchError, match="not the pinned"):
            fetcher(body=BODY[:10]).fetch(pin(), tmp_path / "m.gguf", _quiet)
        assert list(tmp_path.iterdir()) == []

    def test_an_http_error_is_named(self, tmp_path):
        with pytest.raises(FetchError, match="answered 404"):
            fetcher(status=404).fetch(pin(), tmp_path / "m.gguf", _quiet)
        assert list(tmp_path.iterdir()) == []


class TestAtomicity:
    def test_nothing_is_at_the_destination_until_it_is_verified(self, tmp_path):
        """Seen mid-download, the destination is absent: only the .part file exists."""
        dest = tmp_path / "m.gguf"
        seen = []

        def progress(done, total):
            seen.append((dest.exists(), (tmp_path / "m.gguf.part").exists()))

        fetcher().fetch(pin(), dest, progress)
        assert seen and all(state == (False, True) for state in seen)
        assert dest.exists() and not (tmp_path / "m.gguf.part").exists()

    def test_a_verified_copy_is_not_fetched_again(self, tmp_path):
        dest = tmp_path / "m.gguf"
        dest.write_bytes(BODY)
        requests = []
        fetcher(requests=requests).fetch(pin(), dest, _quiet)
        assert requests == []

    def test_a_wrong_copy_is_replaced(self, tmp_path):
        dest = tmp_path / "m.gguf"
        dest.write_bytes(b"x" * len(BODY))
        fetcher().fetch(pin(), dest, _quiet)
        assert dest.read_bytes() == BODY


class TestProgress:
    def test_progress_is_json_lines_ending_with_the_whole_file(self, tmp_path):
        out = io.StringIO()
        lines = JsonLines(out, every=0.0)
        fetcher().fetch(pin(), tmp_path / "m.gguf", lines.downloading("m.gguf"))
        lines.emit("ready", path="m.gguf")
        events = [json.loads(line) for line in out.getvalue().splitlines()]
        assert events[-2] == {"event": "download", "name": "m.gguf", "done": len(BODY),
                              "total": len(BODY)}
        assert events[-1] == {"event": "ready", "path": "m.gguf"}
        assert [e["done"] for e in events[:-1]] == sorted(e["done"] for e in events[:-1])

    def test_progress_is_thinned_but_always_ends(self, tmp_path):
        out = io.StringIO()
        fetcher().fetch(pin(), tmp_path / "m.gguf", JsonLines(out, every=3600).downloading("m"))
        events = [json.loads(line) for line in out.getvalue().splitlines()]
        assert events[-1]["done"] == len(BODY) and len(events) <= 2
