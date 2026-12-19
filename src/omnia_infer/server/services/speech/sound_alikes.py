"""``SoundAlikeTable``: the English words that sound like a word, for ``GET /v1/audio/neighbours``
(1.3).

The table is package data (``data/sound_alikes_en.tsv.gz``), built once from CMUdict and
wordfreq by ``scripts/build/sound_alikes.py`` (its docstring says how) and read on the first
request; a client puts a word among its neighbours in a transcription's ``prompt``, so a word
said alone is told apart from the words it sounds like. No model is involved: the gateway answers
from the table.
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Optional

from omnia_infer.client.schemas.openai.transcription import SoundAlikes

#: The table shipped with the package.
TABLE = Path(__file__).resolve().parent / "data" / "sound_alikes_en.tsv.gz"
#: The most neighbours one request may ask for (the table keeps at most 8 a word).
MAX_LIMIT = 8


class SoundAlikeTable:
    """Words -> their neighbours, most alike and most common first, read once from ``path`` on
    the first lookup (about 0.1 s for 58,000 words; a gateway that never asks never reads it).
    Lookups run on the gateway's one event loop, so the first read needs no lock."""

    def __init__(self, path: Path = TABLE) -> None:
        self.path = path
        self._rows: Optional[dict[str, tuple[str, ...]]] = None

    def neighbours(self, word: str, limit: int = 3, language: str = "en") -> SoundAlikes:
        """At most ``limit`` (1 to :data:`MAX_LIMIT`) neighbours of ``word``: none for a word
        the table does not hold, a phrase, or a language other than English."""
        key = word.strip().lower()
        limit = max(1, min(int(limit), MAX_LIMIT))
        if not (language or "en").lower().startswith("en") or not key:
            return SoundAlikes(word=key, language=language)
        return SoundAlikes(word=key, language=language,
                           neighbours=self._table().get(key, ())[:limit])

    def _table(self) -> dict[str, tuple[str, ...]]:
        if self._rows is None:
            self._rows = self._read() if self.path.is_file() else {}
        return self._rows

    def _read(self) -> dict[str, tuple[str, ...]]:
        rows: dict[str, tuple[str, ...]] = {}
        with gzip.open(self.path, "rt", encoding="utf-8") as handle:
            for line in handle:
                word, _, neighbours = line.rstrip("\n").partition("\t")
                if word and neighbours:
                    rows[word] = tuple(neighbours.split())
        return rows
