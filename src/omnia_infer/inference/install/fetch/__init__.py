"""Downloading what ``install/`` decided to fetch.

    pinned.py    PinnedFetch, Fetcher, FetchError, FetchCancelled, FetchProgress, no_progress:
                 one asset, verified by size and SHA-256, resumable
    archive.py   Archive, UnsafeArchive: a fetched ``.zip``/``.tar.gz``, unpacked safely
"""

from omnia_infer.inference.install.fetch.archive import Archive, UnsafeArchive
from omnia_infer.inference.install.fetch.pinned import (
    FetchCancelled,
    Fetcher,
    FetchError,
    FetchProgress,
    PinnedFetch,
    no_progress,
)

__all__ = ["Archive", "FetchCancelled", "FetchError", "FetchProgress", "Fetcher", "PinnedFetch",
           "UnsafeArchive", "no_progress"]
