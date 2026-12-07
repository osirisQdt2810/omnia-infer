"""Downloading what ``install/`` decided to fetch.

    pinned_fetch.py    PinnedFetch: one asset, verified by size and SHA-256, resumable
    archive.py          Archive: a fetched ``.zip``/``.tar.gz``, unpacked safely
    fetch_progress.py   FetchProgress: the ``(done, total)`` callback shape
"""

from omnia_infer.install.fetch.archive import Archive, UnsafeArchive
from omnia_infer.install.fetch.fetch_progress import FetchProgress, no_progress
from omnia_infer.install.fetch.pinned_fetch import FetchError, PinnedFetch

__all__ = ["Archive", "FetchError", "FetchProgress", "PinnedFetch", "UnsafeArchive", "no_progress"]
