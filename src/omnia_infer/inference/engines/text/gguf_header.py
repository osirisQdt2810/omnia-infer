"""A GGUF file's metadata, read once from its header with the stdlib alone.

    GgufHeader  one file's metadata: its architecture, and each ``<arch>.<key>`` value
    GgufError   not a GGUF file, or one cut short

The layout (GGUF v2 and v3, little-endian): the magic ``GGUF``, a ``uint32`` version, a ``uint64``
tensor count and a ``uint64`` key count, then each key as a length-prefixed UTF-8 string, a
``uint32`` value type and the value. Only the metadata is read, never a tensor. The
``tokenizer.*`` keys are skipped, not kept: a vocabulary is most of a header, and nothing here
reads one.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, BinaryIO, ClassVar, Mapping, Optional

_MAGIC = b"GGUF"
_STRING, _ARRAY = 8, 9
#: Each fixed-size value type's ``struct`` format.
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q",
            11: "<q", 12: "<d"}
#: Beyond these the header is not one llama.cpp wrote: a damaged file, read no further.
_MAX_KEYS = 1 << 16
_MAX_STRING = 1 << 24
_MAX_ITEMS = 1 << 26
_SKIPPED_PREFIX = "tokenizer."


class GgufError(ValueError):
    """Not a GGUF file, a version this reader does not know, or a header cut short."""


class _Cursor:
    """Little-endian reads from a binary stream, each one checked for a short read."""

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream

    def take(self, size: int) -> bytes:
        data = self._stream.read(size)
        if len(data) != size:
            raise GgufError("the GGUF header is cut short")
        return data

    def scalar(self, fmt: str) -> Any:
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def count(self, limit: int, what: str) -> int:
        value = self.scalar("<Q")
        if value > limit:
            raise GgufError(f"the GGUF header says {value} {what}: not a header llama.cpp wrote")
        return value

    def string(self) -> str:
        return self.take(self.count(_MAX_STRING, "bytes in one string")).decode("utf-8",
                                                                               "replace")

    def skip_string(self) -> None:
        size = self.count(_MAX_STRING, "bytes in one string")
        self._stream.seek(size, 1)

    def value(self, kind: int, keep: bool) -> Any:
        """One value of type ``kind``; None, read past and dropped, unless ``keep``."""
        if kind in _SCALARS:
            return self.scalar(_SCALARS[kind])
        if kind == _STRING:
            if keep:
                return self.string()
            self.skip_string()
            return None
        if kind == _ARRAY:
            item_kind = self.scalar("<I")
            items = self.count(_MAX_ITEMS, "items in one array")
            if item_kind in _SCALARS and not keep:
                self._stream.seek(items * struct.calcsize(_SCALARS[item_kind]), 1)
                return None
            values = [self.value(item_kind, keep) for _ in range(items)]
            return values if keep else None
        raise GgufError(f"the GGUF header holds a value of unknown type {kind}")


class GgufHeader:
    """The metadata of one GGUF file, as its keys name it (``qwen3.context_length``)."""

    #: Each file's header, by (path, size, mtime): read once however often it is asked for.
    _read: ClassVar[dict[tuple[str, int, int], "GgufHeader"]] = {}

    def __init__(self, metadata: Mapping[str, Any]) -> None:
        self.metadata = dict(metadata)

    @classmethod
    def read(cls, path: Path) -> "GgufHeader":
        """``path``'s header, read on the first call for this file as it is now.

        Raises:
            GgufError: it is not a GGUF file (or one this reader knows), or it is cut short.
            OSError: it cannot be read.
        """
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        header = cls._read.get(key)
        if header is None:
            with path.open("rb") as stream:
                header = cls.parse(stream)
            cls._read[key] = header
        return header

    @classmethod
    def parse(cls, stream: BinaryIO) -> "GgufHeader":
        """The header at the start of ``stream``.

        Raises:
            GgufError: as :meth:`read`.
        """
        cursor = _Cursor(stream)
        if cursor.take(4) != _MAGIC:
            raise GgufError("not a GGUF file")
        version = cursor.scalar("<I")
        if version not in (2, 3):
            raise GgufError(f"GGUF version {version} is not one this reader knows (2 or 3)")
        cursor.scalar("<Q")  # the tensor count: nothing here reads a tensor
        metadata: dict[str, Any] = {}
        for _ in range(cursor.count(_MAX_KEYS, "metadata keys")):
            key = cursor.string()
            keep = not key.startswith(_SKIPPED_PREFIX)
            value = cursor.value(cursor.scalar("<I"), keep)
            if keep:
                metadata[key] = value
        return cls(metadata)

    @property
    def architecture(self) -> str:
        return str(self.metadata.get("general.architecture", ""))

    def arch_value(self, key: str, default: Optional[Any] = None) -> Any:
        """``<architecture>.<key>``: ``block_count``, ``attention.head_count_kv``, ..."""
        return self.metadata.get(f"{self.architecture}.{key}", default)

    def context_length(self) -> int:
        """The context the model was trained on; 0 when the header does not say."""
        value = self.arch_value("context_length", 0)
        return value if isinstance(value, int) and not isinstance(value, bool) else 0
