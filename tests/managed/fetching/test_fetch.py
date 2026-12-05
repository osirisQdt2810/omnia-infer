"""Downloading a pinned file: its size and digest, or nothing left behind. No network: every
response comes from an httpx MockTransport."""

from __future__ import annotations

import hashlib

import httpx
import pytest

from omnia_infer.managed.fetching import FetchError, PinnedFetch
from omnia_infer.managed.pins import PinnedAsset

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
