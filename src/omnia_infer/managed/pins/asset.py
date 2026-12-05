"""A file to download, pinned by its URL, its size and its SHA-256."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class PinnedAsset:
    """A file to download, which must be exactly ``size`` bytes with this SHA-256."""

    url: str
    size: int
    sha256: str
    #: Where it goes inside its model's folder, for a model of several files (a Whisper model's
    #: ``model.bin``, ``tokenizer.json``, ...); "" for a file that is the model itself.
    path: str = ""

    @classmethod
    def huggingface(cls, repo: str, revision: str, path: str, size: int,
                    sha256: str) -> PinnedAsset:
        """``path`` in the Hugging Face repository ``repo`` at the commit ``revision``."""
        return cls(f"https://huggingface.co/{repo}/resolve/{revision}/{path}", size, sha256,
                   path)

    @property
    def name(self) -> str:
        return self.url.rsplit("/", 1)[-1]
