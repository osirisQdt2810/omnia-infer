"""Reading a ``multipart/form-data`` body, as an OpenAI audio request sends one.

The standard library's MIME parser does it (``cgi`` is gone from 3.13): the body is prefixed with
the header it was sent under, which is exactly the message that parser expects. The gateway reads
the ``model`` field out of a transcription request to route it; the speech worker reads the whole
form. Neither needs a third-party form parser.
"""

from __future__ import annotations

import dataclasses
import email.message
import email.parser
import email.policy
from typing import Any, Optional, cast

#: The largest body a speech request may carry: ten minutes of 48 kHz 16-bit stereo WAV, with
#: headroom. A larger one is refused before it is read into memory.
MAX_BODY_BYTES = 120 * 1024 * 1024


class FormError(ValueError):
    """The body is not a readable multipart form."""


@dataclasses.dataclass(frozen=True)
class MultipartForm:
    """A form's text fields (a name may repeat, as ``timestamp_granularities[]`` does) and its
    file parts."""

    fields: dict[str, list[str]]
    files: dict[str, bytes]

    @staticmethod
    def is_multipart(content_type: str) -> bool:
        return content_type.lower().startswith("multipart/form-data")

    @classmethod
    def parse(cls, content_type: str, body: bytes) -> MultipartForm:
        """Split ``body`` into its fields and files.

        Raises:
            FormError: it is not multipart, or not well formed.
        """
        if not cls.is_multipart(content_type):
            raise FormError("expected multipart/form-data")
        message = cast(
            "email.message.EmailMessage",
            email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
                f"Content-Type: {content_type}\r\n\r\n".encode("latin-1") + body))
        if not message.is_multipart():
            raise FormError("malformed multipart body")
        fields: dict[str, list[str]] = {}
        files: dict[str, bytes] = {}
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            raw = part.get_payload(decode=True)
            payload = raw if isinstance(raw, bytes) else b""
            if part.get_filename() is not None:
                files[str(name)] = payload
            else:
                fields.setdefault(str(name), []).append(payload.decode("utf-8", "replace"))
        return cls(fields, files)

    def get(self, name: str, default: str = "") -> str:
        """The field's first value, or ``default``."""
        values = self.fields.get(name)
        return values[0] if values else default

    def all(self, name: str) -> list[str]:
        """Every value of the field."""
        return list(self.fields.get(name, []))


async def read_capped(request: Any, limit: Optional[int] = None) -> Optional[bytes]:
    """A Starlette request's body, or None when it is over ``limit`` bytes (default
    :data:`MAX_BODY_BYTES`): refused by its declared length before anything is read, and
    otherwise read no further than the limit."""
    limit = MAX_BODY_BYTES if limit is None else limit
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        return None
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)
