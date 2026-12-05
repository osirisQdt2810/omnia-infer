"""A file to download, pinned by its URL, its size and its SHA-256."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class PinnedAsset:
    """A file to download, which must be exactly ``size`` bytes with this SHA-256."""

    url: str
    size: int
    sha256: str

    @property
    def name(self) -> str:
        return self.url.rsplit("/", 1)[-1]
