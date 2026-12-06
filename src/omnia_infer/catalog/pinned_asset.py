"""``PinnedAsset``: a file to download, pinned by its URL, size and SHA-256 (unchanged, 0.5)."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class PinnedAsset:
    url: str
    size: int
    sha256: str
    #: Where it goes inside its model's folder; "" for a file that is the model itself.
    path: str = ""

    @classmethod
    def huggingface(cls, repo: str, revision: str, path: str, size: int,
                    sha256: str) -> "PinnedAsset":
        return cls(f"https://huggingface.co/{repo}/resolve/{revision}/{path}", size, sha256, path)

    @property
    def name(self) -> str:
        return self.url.rsplit("/", 1)[-1]
