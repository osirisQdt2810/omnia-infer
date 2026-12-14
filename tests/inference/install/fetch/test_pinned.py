"""``PinnedFetch``: verified by size and SHA-256; a ``.part`` left behind is resumed."""

from __future__ import annotations

import contextlib
import hashlib

import pytest

from omnia_infer.inference.catalog import PinnedAsset
from omnia_infer.inference.install.fetch.pinned import FetchError, PinnedFetch

_BODY = b"0123456789" * 100  # 1000 bytes
_SHA256 = hashlib.sha256(_BODY).hexdigest()


class FakeFetcher:
    """Serves ``_BODY`` in two halves, honouring a Range request for the second half."""

    def __init__(self, fail_first: bool = False):
        self.calls = []
        self.fail_first = fail_first

    @contextlib.contextmanager
    def stream(self, url, *, start=0):
        self.calls.append(start)
        if self.fail_first and not self.calls[:-1]:
            yield 500, iter(())
            return
        if start:
            yield 206, iter([_BODY[start:]])
        else:
            yield 200, iter([_BODY])


def _asset():
    return PinnedAsset("http://example/model.bin", len(_BODY), _SHA256)


def test_a_fresh_fetch_is_verified_and_renamed_into_place(tmp_path):
    dest = tmp_path / "model.bin"
    PinnedFetch(FakeFetcher()).fetch(_asset(), dest)
    assert dest.read_bytes() == _BODY
    assert not dest.with_suffix(dest.suffix + ".part").exists()


def test_an_already_verified_file_is_not_refetched(tmp_path):
    dest = tmp_path / "model.bin"
    dest.write_bytes(_BODY)
    fetcher = FakeFetcher()
    PinnedFetch(fetcher).fetch(_asset(), dest)
    assert fetcher.calls == []


def test_a_part_file_is_resumed_with_a_range_request(tmp_path):
    dest = tmp_path / "model.bin"
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(_BODY[:400])
    fetcher = FakeFetcher()
    PinnedFetch(fetcher).fetch(_asset(), dest)
    assert fetcher.calls == [400]
    assert dest.read_bytes() == _BODY


def test_a_size_matched_but_wrong_digest_file_is_replaced(tmp_path):
    """A file already at the pinned size, but corrupt (or from a stale pin): verified once at
    size-match, found wrong, and re-fetched rather than trusted."""
    dest = tmp_path / "model.bin"
    dest.write_bytes(b"x" * len(_BODY))  # same size as the pinned asset, wrong content
    fetcher = FakeFetcher()

    PinnedFetch(fetcher).fetch(_asset(), dest)

    assert fetcher.calls == [0]  # fetched fresh, not resumed
    assert dest.read_bytes() == _BODY
    assert not dest.with_name(dest.name + ".part").exists()


def test_a_mismatched_digest_removes_the_part_and_raises(tmp_path):
    class WrongBytesFetcher:
        @contextlib.contextmanager
        def stream(self, url, *, start=0):
            yield 200, iter([b"x" * len(_BODY)])

    dest = tmp_path / "model.bin"
    with pytest.raises(FetchError, match="not the pinned file"):
        PinnedFetch(WrongBytesFetcher()).fetch(_asset(), dest)
    assert not dest.with_name(dest.name + ".part").exists()
    assert not dest.exists()


def test_progress_reports_bytes_done_and_total(tmp_path):
    seen = []
    PinnedFetch(FakeFetcher()).fetch(_asset(), tmp_path / "model.bin",
                                     progress=lambda done, total: seen.append((done, total)))
    assert seen[-1] == (len(_BODY), len(_BODY))


def test_combined_progress_fills_each_part_by_its_weight():
    from omnia_infer.inference.install.fetch.pinned import CombinedProgress

    seen = []
    overall = CombinedProgress(lambda done, total: seen.append(done / total), [100, 300])
    first, second = overall.part(0), overall.part(1)
    first(0, 10)
    first(10, 10)       # the first file done: a quarter, not the whole bar
    second(0, 3000)
    second(1500, 3000)
    second(3000, 3000)
    assert seen == [0.0, 0.25, 0.25, 0.625, 1.0]


def test_a_part_of_no_known_size_still_moves_the_bar_a_little():
    from omnia_infer.inference.install.fetch.pinned import CombinedProgress

    seen = []
    overall = CombinedProgress(lambda done, total: seen.append((done, total)), [0, 999])
    overall.part(0)(1, 1)
    assert seen == [(1, 1000)]


def test_download_takes_a_file_with_no_pin_whole(tmp_path):
    dest = tmp_path / "kit.zip"
    done = []

    assert PinnedFetch(FakeFetcher()).download("http://example/kit.zip", dest,
                                               lambda d, t: done.append((d, t))) == dest
    assert dest.read_bytes() == _BODY and done == [(len(_BODY), len(_BODY))]


def test_download_leaves_nothing_on_an_error_or_a_cancel(tmp_path):
    from omnia_infer.inference.install.fetch.pinned import FetchCancelled

    dest = tmp_path / "kit.zip"
    with pytest.raises(FetchError, match="answered 500"):
        PinnedFetch(FakeFetcher(fail_first=True)).download("http://example/kit.zip", dest)
    with pytest.raises(FetchCancelled):
        PinnedFetch(FakeFetcher()).download("http://example/kit.zip", dest,
                                            cancelled=lambda: True)
    assert list(tmp_path.iterdir()) == []
