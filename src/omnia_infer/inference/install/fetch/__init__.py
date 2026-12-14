"""Downloading what ``install/`` decided to fetch.

    pinned.py    PinnedFetch, Fetcher, FetchError, FetchCancelled, FetchProgress, no_progress,
                 CombinedProgress: one asset, verified by size and SHA-256, resumable
    archive.py   Archive, UnsafeArchive: a fetched ``.zip``/``.tar.gz``, unpacked safely
    bundle.py    BundleFetcher: a member of a platform's release kit, fetched once and verified
"""

from omnia_infer.inference.install.fetch.archive import Archive, UnsafeArchive
from omnia_infer.inference.install.fetch.bundle import BundleFetcher
from omnia_infer.inference.install.fetch.pinned import (
    CombinedProgress,
    FetchCancelled,
    Fetcher,
    FetchError,
    FetchProgress,
    PinnedFetch,
    no_progress,
)

__all__ = ["Archive", "BundleFetcher", "CombinedProgress", "FetchCancelled", "FetchError",
           "FetchProgress", "Fetcher", "PinnedFetch", "UnsafeArchive", "no_progress"]
