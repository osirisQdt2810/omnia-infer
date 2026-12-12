"""The PrefixStore (D33): a lane's exact cache of the tokens of prompt segments it has encoded, so
a prompt that starts as an earlier one did (the same system prompt, the same history) is
encoded only past what is cached, as llm-d's tokenizer pool does with its prefix store.

Unlike llm-d's fixed character chunks, a segment ends right after a special token (``<|im_end|>``
…): HF ``tokenizers`` splits its input at added tokens before anything else and encodes each
piece alone, so the tokens of text cut there join exactly. Segment keys chain over the text
before them, ``blake2b-64(parent ++ fingerprint ++ segment text)``, so a segment is found only
after the same text. A tokenizer that does not split that way (Metaspace with
``prepend_scheme = "first"``) fails the store's self-check: its first splices are compared with
a whole encode, and one difference turns splicing off for its fingerprint. Pure: the standard
library only.

Holds: ``SpecialSplit`` and ``PrefixStore``.
"""

from __future__ import annotations

import array
import collections
import hashlib
import re
from typing import ClassVar, Iterable, Sequence


class SpecialSplit:
    """Where a text may be cut: right after each special token, leftmost and longest first, as
    ``tokenizers`` finds them."""

    def __init__(self, specials: Iterable[str]) -> None:
        ordered = sorted({s for s in specials if s}, key=lambda s: (-len(s), s))
        self._pattern = re.compile("|".join(re.escape(s) for s in ordered)) if ordered else None

    def boundaries(self, text: str) -> list[int]:
        """The offsets right after each special token in ``text``, in order."""
        if self._pattern is None:
            return []
        return [match.end() for match in self._pattern.finditer(text)]


class PrefixStore:
    """One tokenizer's segments, by chained key: their token ids, in an LRU bounded in tokens
    and in segments."""

    max_tokens: ClassVar[int] = 1 << 22
    max_segments: ClassVar[int] = 1 << 16
    #: Splices compared with a whole encode before splicing is trusted.
    verify_first: ClassVar[int] = 16

    def __init__(self, fingerprint: str, split: SpecialSplit) -> None:
        self.fingerprint = fingerprint
        self.split = split
        self._salt = fingerprint.encode("utf-8")
        self._segments: collections.OrderedDict[int, array.array] = collections.OrderedDict()
        self._tokens = 0
        self._checks = 0
        self._splicing = True

    @property
    def splicing(self) -> bool:
        """Whether cached segments may be joined with fresh ones (the self-check holds)."""
        return self._splicing

    @property
    def tokens(self) -> int:
        """Tokens held, over every segment."""
        return self._tokens

    def __len__(self) -> int:
        return len(self._segments)

    def needs_check(self) -> bool:
        """Whether the next splice is to be compared with a whole encode."""
        return self._splicing and self._checks < self.verify_first

    def checked(self, equal: bool) -> None:
        """A splice's comparison: one difference turns splicing off, and empties the store."""
        self._checks += 1
        if not equal:
            self._splicing = False
            self._segments.clear()
            self._tokens = 0

    def _key(self, parent: int, segment: str) -> int:
        digest = hashlib.blake2b(parent.to_bytes(8, "big") + self._salt + b"\x1f"
                                 + segment.encode("utf-8", "surrogatepass"), digest_size=8)
        return int.from_bytes(digest.digest(), "big")

    def lookup(self, text: str) -> tuple[array.array, int]:
        """The tokens of ``text``'s longest run of cached leading segments, and the characters
        they cover (0: none)."""
        found = array.array("I")
        if not self._splicing:
            return found, 0
        parent, start = 0, 0
        for end in self.split.boundaries(text):
            key = self._key(parent, text[start:end])
            ids = self._segments.get(key)
            if ids is None:
                break
            self._segments.move_to_end(key)
            found.extend(ids)
            parent, start = key, end
        return found, start

    def store(self, text: str, start: int, ids: Sequence[int],
              offsets: Sequence[tuple[int, int]]) -> None:
        """Keep the segments of ``text[start:]`` that end at a boundary: ``ids`` are its tokens
        and ``offsets`` their character spans in ``text[start:]``; ``text[:start]`` is already
        cached (a run of whole segments)."""
        if not self._splicing:
            return
        parent, cut = 0, 0
        boundaries = self.split.boundaries(text)
        for end in boundaries:
            if end > start:
                break
            parent, cut = self._key(parent, text[cut:end]), end
        pending = [b for b in boundaries if b > start]
        index, first = 0, 0
        for end in pending:
            while index < len(ids) and start + offsets[index][1] < end:
                index += 1
            if index >= len(ids) or start + offsets[index][1] != end:
                return  # the tokens do not end there: nothing past it is kept
            index += 1
            key = self._key(parent, text[cut:end])
            if key not in self._segments:
                self._put(key, array.array("I", ids[first:index]))
            else:
                self._segments.move_to_end(key)
            parent, cut, first = key, end, index

    def _put(self, key: int, ids: array.array) -> None:
        if len(ids) > self.max_tokens:
            return
        self._segments[key] = ids
        self._tokens += len(ids)
        while self._tokens > self.max_tokens or len(self._segments) > self.max_segments:
            _key, dropped = self._segments.popitem(last=False)
            self._tokens -= len(dropped)
