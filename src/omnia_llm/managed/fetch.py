"""Downloading a pinned file: exactly its size, exactly its SHA-256, or nothing.

A download is written beside its destination as ``<name>.part`` and renamed into place only once
its size and digest match the pin, so a file at the destination is always a verified one, and
an interrupted or tampered download leaves nothing that looks finished. Progress goes to a
callback, which the CLI prints as JSON lines (:class:`JsonLines`).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import IO, Callable, Optional

import httpx

from omnia_llm.managed.builds import PinnedAsset

#: How much is read and hashed at a time.
_CHUNK = 1024 * 1024

#: ``progress(done, total)`` in bytes.
Progress = Callable[[int, int], None]


class FetchError(RuntimeError):
    """The file could not be fetched, or was not the pinned one. Nothing was left in place."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PinnedFetch:
    """Fetches pinned assets over one HTTP client."""

    def __init__(self, client: Optional[httpx.Client] = None) -> None:
        self._client = client or httpx.Client(
            follow_redirects=True, timeout=httpx.Timeout(60.0, connect=30.0))

    def fetch(self, asset: PinnedAsset, dest: Path, progress: Progress) -> Path:
        """``asset`` at ``dest``, downloaded unless a verified copy is already there.

        Raises:
            FetchError: on an HTTP error, or a file of another size or digest.
        """
        dest = Path(dest)
        if dest.is_file() and dest.stat().st_size == asset.size and \
                sha256_of(dest) == asset.sha256:
            progress(asset.size, asset.size)
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        try:
            digest = self._download(asset, part, progress)
            if digest != asset.sha256:
                raise FetchError(f"{asset.name} is not the pinned file: its SHA-256 is {digest}, "
                                 f"not {asset.sha256}")
            os.replace(part, dest)
        finally:
            with contextlib.suppress(FileNotFoundError):
                part.unlink()
        return dest

    def _download(self, asset: PinnedAsset, part: Path, progress: Progress) -> str:
        digest = hashlib.sha256()
        done = 0
        try:
            with self._client.stream("GET", asset.url) as response, open(part, "wb") as out:
                if response.status_code != 200:
                    raise FetchError(f"{asset.name}: the server answered "
                                     f"{response.status_code}")
                for chunk in response.iter_bytes(_CHUNK):
                    done += len(chunk)
                    if done > asset.size:
                        raise FetchError(f"{asset.name} is larger than the pinned "
                                         f"{asset.size} bytes")
                    digest.update(chunk)
                    out.write(chunk)
                    progress(done, asset.size)
        except httpx.HTTPError as exc:
            raise FetchError(f"{asset.name}: {exc or type(exc).__name__}") from exc
        if done != asset.size:
            raise FetchError(f"{asset.name} is {done} bytes, not the pinned {asset.size}")
        return digest.hexdigest()


class JsonLines:
    """Progress as one JSON object per line, for a program to read (Omnia shows it).

    ``{"event": "download", "name": ..., "done": bytes, "total": bytes}`` at most every
    ``every`` seconds and once at the end of each file, then whatever the command reports with
    :meth:`emit` (``ready``, ``error``).
    """

    def __init__(self, out: Optional[IO[str]] = None, every: float = 0.25) -> None:
        self._out = out or sys.stdout
        self._every = every
        self._last = 0.0

    def emit(self, event: str, **fields: object) -> None:
        self._out.write(json.dumps({"event": event, **fields}) + "\n")
        self._out.flush()

    def downloading(self, name: str) -> Progress:
        def progress(done: int, total: int) -> None:
            now = time.monotonic()
            if done >= total or now - self._last >= self._every:
                self._last = now
                self.emit("download", name=name, done=done, total=total)

        return progress
