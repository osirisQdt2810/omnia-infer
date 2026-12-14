"""Fetching one pinned asset: verified by size and SHA-256, resumable.

    FetchProgress, no_progress  ``progress(done, total)`` in bytes — the one callback shape
    CombinedProgress            several parts' own progress as one, weighted by size
    FetchError, FetchCancelled  why a fetch stopped
    Fetcher                     the transport seam
    PinnedFetch                 one asset, verified, resumable; or a file whose members are
                                verified instead (``download``: a release kit)
"""

from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path
from typing import Callable, Optional, Protocol, Sequence

from omnia_infer.inference.catalog import PinnedAsset

FetchProgress = Callable[[int, int], None]


def no_progress(_done: int, _total: int) -> None:
    """A fetch that nobody is watching."""


class CombinedProgress:
    """Several parts done one after another (a plan's steps, a model's files), each reporting
    its own ``(done, total)``, as one ``(done, total)`` over all of them: each part fills its
    own share, weighted by its size, so the first part finishing is not the whole bar."""

    def __init__(self, progress: FetchProgress, weights: Sequence[int]) -> None:
        self._progress = progress
        #: A part of no known size (a Python range) still moves the bar a little.
        self._weights = [max(1, int(w)) for w in weights]
        self._total = sum(self._weights)

    def part(self, index: int) -> FetchProgress:
        """The callback for part ``index``: its own ``(done, total)``, of any unit."""
        base = sum(self._weights[:index])
        weight = self._weights[index]

        def report(done: int, total: int) -> None:
            share = weight if total <= 0 else weight * min(max(done, 0), total) // total
            self._progress(base + share, self._total)

        return report


#: How much is read and hashed at a time.
_CHUNK = 1024 * 1024


class FetchError(RuntimeError):
    """The file could not be fetched, or was not the pinned one. Nothing was left in place."""


class FetchCancelled(FetchError):
    """Stopped by its own ``cancelled`` callable, mid-download — the ``.part`` file is kept for
    the next attempt to resume from (§2.4's own "download economy"), never a failure to show."""


class Fetcher(Protocol):
    """The transport seam: a GET, optionally resumed from ``start`` bytes, body streamed."""

    def stream(self, url: str, *, start: int = 0):
        """A context manager yielding ``(status, iter_bytes())``."""


class _HttpxFetcher:
    def __init__(self) -> None:
        import httpx

        self._client = httpx.Client(follow_redirects=True,
                                    timeout=httpx.Timeout(60.0, connect=30.0))

    @contextlib.contextmanager
    def stream(self, url: str, *, start: int = 0):
        headers = {"Range": f"bytes={start}-"} if start else {}
        with self._client.stream("GET", url, headers=headers) as response:
            yield response.status_code, response.iter_bytes(_CHUNK)


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PinnedFetch:
    """Fetches pinned assets, resuming a ``.part`` left by a previous cancel or failure."""

    def __init__(self, fetcher: Optional[Fetcher] = None) -> None:
        self._fetcher = fetcher or _HttpxFetcher()

    def fetch(self, asset: PinnedAsset, dest: Path, progress: FetchProgress = no_progress,
             cancelled: Callable[[], bool] = lambda: False) -> Path:
        """``asset`` at ``dest``, downloaded unless a verified copy is already there.

        Raises:
            FetchError: on an HTTP error, or a file of another size or digest.
            FetchCancelled: ``cancelled()`` turned true mid-download.
        """
        dest = Path(dest)
        if dest.is_file() and dest.stat().st_size == asset.size and \
                _sha256_of(dest) == asset.sha256:
            progress(asset.size, asset.size)
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        digest_so_far, done = self._resume_point(part, asset)
        self._download(asset, part, progress, start=done, digest=digest_so_far,
                       cancelled=cancelled)
        if _sha256_of(part) != asset.sha256:
            part.unlink(missing_ok=True)
            raise FetchError(f"{asset.name} is not the pinned file: its SHA-256 did not "
                             f"match {asset.sha256}")
        os.replace(part, dest)
        return dest

    def download(self, url: str, dest: Path, progress: FetchProgress = no_progress,
                 cancelled: Callable[[], bool] = lambda: False) -> Path:
        """``url`` at ``dest``, whole, with no pin of its own: only for a file whose contents are
        each verified once read (a release kit's members, ``BundleFetcher``). Nothing is left in
        place on a failure.

        Raises:
            FetchError: on an HTTP or transport error.
            FetchCancelled: ``cancelled()`` turned true mid-download.
        """
        dest = Path(dest)
        name = dest.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(name + ".part")
        done = 0
        try:
            with self._fetcher.stream(url) as (status, chunks):
                if status != 200:
                    raise FetchError(f"{name}: the server answered {status}")
                with open(part, "wb") as out:
                    for chunk in chunks:
                        if cancelled():
                            raise FetchCancelled(f"{name}: cancelled at {done} bytes")
                        done += len(chunk)
                        out.write(chunk)
        except FetchError:
            part.unlink(missing_ok=True)
            raise
        except Exception as exc:  # noqa: BLE001 - boundary: httpx raises many kinds
            part.unlink(missing_ok=True)
            raise FetchError(f"{name}: {exc or type(exc).__name__}") from exc
        os.replace(part, dest)
        progress(done, done)
        return dest

    def _resume_point(self, part: Path, asset: PinnedAsset) -> tuple["hashlib._Hash", int]:
        """What is already in ``part``, as a running digest and its byte count; fresh (and the
        stale file dropped) when it is not a valid prefix (bigger than the pin, say)."""
        digest = hashlib.sha256()
        if not part.is_file():
            return digest, 0
        size = part.stat().st_size
        if size > asset.size:
            part.unlink(missing_ok=True)
            return digest, 0
        with open(part, "rb") as handle:
            for chunk in iter(lambda: handle.read(_CHUNK), b""):
                digest.update(chunk)
        return digest, size

    def _download(self, asset: PinnedAsset, part: Path, progress: FetchProgress, *, start: int,
                 digest, cancelled: Callable[[], bool] = lambda: False) -> None:
        done = start
        progress(done, asset.size)
        try:
            with self._fetcher.stream(asset.url, start=start) as (status, chunks):
                resumed = start > 0 and status == 206
                mode = "ab" if resumed else "wb"
                if not resumed:
                    done = 0
                    digest = hashlib.sha256()
                if status not in (200, 206):
                    raise FetchError(f"{asset.name}: the server answered {status}")
                with open(part, mode) as out:
                    for chunk in chunks:
                        if cancelled():
                            raise FetchCancelled(f"{asset.name}: cancelled at {done} of "
                                                 f"{asset.size} bytes")
                        done += len(chunk)
                        if done > asset.size:
                            raise FetchError(f"{asset.name} is larger than the pinned "
                                             f"{asset.size} bytes")
                        digest.update(chunk)
                        out.write(chunk)
                        progress(done, asset.size)
        except FetchError:
            raise
        except Exception as exc:  # noqa: BLE001 - boundary: httpx raises many kinds
            raise FetchError(f"{asset.name}: {exc or type(exc).__name__}") from exc
        if done != asset.size:
            raise FetchError(f"{asset.name} is {done} bytes, not the pinned {asset.size}")
