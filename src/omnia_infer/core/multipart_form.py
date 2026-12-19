"""Reading a ``multipart/form-data`` body, as an OpenAI audio request sends one.

The body is split on its boundary as bytes: a part's payload is sliced out of the body as it is,
never decoded to text and back (an audio file stays its own bytes, and a 120 MB upload is not
turned into several copies of itself), and a reader that only wants the text fields
(``fields_only``, the gateway routing on ``model``) never copies the file at all. Each part's
headers, a few lines, go through the standard library's header parser. A part is a file when its
``Content-Disposition`` names a ``filename``, and only then.

Holds: ``FormError``, ``MultipartForm``.
"""

from __future__ import annotations

import dataclasses
import email.message
import email.parser
import email.policy
import email.utils
from typing import Optional, cast

_DISPOSITION = "content-disposition"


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
    def parse(cls, content_type: str, body: bytes, *, fields_only: bool = False) -> MultipartForm:
        """Split ``body`` into its fields and (unless ``fields_only``) its files.

        Raises:
            FormError: it is not multipart, has no boundary, or a part is not well formed.
        """
        if not cls.is_multipart(content_type):
            raise FormError("expected multipart/form-data")
        header = email.message.Message()
        header["content-type"] = content_type
        boundary = header.get_param("boundary")
        if not isinstance(boundary, str) or not boundary:
            raise FormError("the multipart body has no boundary")
        delimiter = b"--" + boundary.encode("latin-1")
        fields: dict[str, list[str]] = {}
        files: dict[str, bytes] = {}
        # The first delimiter opens the body, or follows a preamble's CRLF (RFC 2046).
        if body.startswith(delimiter):
            start = 0
        else:
            start = body.find(b"\r\n" + delimiter)
            if start < 0:
                raise FormError("malformed multipart body")
            start += 2
        while True:
            start += len(delimiter)
            if body.startswith(b"--", start):
                break  # the closing delimiter
            end = cls._part_end(body, delimiter, start)
            if end < 0:
                raise FormError("malformed multipart body: it never closes")
            head_end = body.find(b"\r\n\r\n", start, end + 2)
            if head_end < 0:
                raise FormError("malformed multipart part: no blank line after its headers")
            headers = cast(email.message.Message, email.parser.HeaderParser(
                policy=email.policy.HTTP).parsestr(
                    body[start:head_end].lstrip(b"\r\n").decode("utf-8", "replace")))
            name = cls._param(headers, "name")
            payload_start = head_end + 4
            if name:
                if cls._param(headers, "filename") is not None:
                    if not fields_only:
                        files[name] = body[payload_start:end]
                else:
                    fields.setdefault(name, []).append(
                        body[payload_start:end].decode("utf-8", "replace"))
            start = end + 2
        return cls(fields, files)

    def encode(self, boundary: str = "omnia-infer-form-boundary") -> tuple[str, bytes]:
        """``(content type, body)``: this form written as ``multipart/form-data`` (each file
        part named ``<name>.bin``), the way :meth:`parse` reads it back (1.5: the gateway's
        live-transcription calls to a speech worker)."""
        delimiter = f"--{boundary}".encode("latin-1")
        parts = []
        for name, values in self.fields.items():
            for value in values:
                parts.append(delimiter + f'\r\nContent-Disposition: form-data; name="{name}"'
                             f"\r\n\r\n".encode() + value.encode("utf-8"))
        for name, data in self.files.items():
            parts.append(delimiter + f'\r\nContent-Disposition: form-data; name="{name}"; '
                         f'filename="{name}.bin"\r\nContent-Type: application/octet-stream'
                         f"\r\n\r\n".encode() + data)
        body = b"\r\n".join(parts) + b"\r\n" + delimiter + b"--\r\n"
        return f"multipart/form-data; boundary={boundary}", body

    def get(self, name: str, default: str = "") -> str:
        """The field's first value, or ``default``."""
        values = self.fields.get(name)
        return values[0] if values else default

    def all(self, name: str) -> list[str]:
        """Every value of the field."""
        return list(self.fields.get(name, []))

    @staticmethod
    def _param(headers: email.message.Message, name: str) -> Optional[str]:
        """A Content-Disposition parameter, RFC 2231 encoded (``name*=utf-8''...``) or not."""
        value = headers.get_param(name, header=_DISPOSITION)
        if value is None:
            return None
        return email.utils.collapse_rfc2231_value(value)

    @staticmethod
    def _part_end(body: bytes, delimiter: bytes, start: int) -> int:
        """Where the part beginning at ``start`` ends: the next CRLF and delimiter that is followed
        by CRLF, ``--`` or white space (RFC 2046), not merely one the payload happens to contain as
        a prefix. -1 when there is none."""
        marker = b"\r\n" + delimiter
        end = body.find(marker, start)
        while end >= 0:
            after = body[end + len(marker):end + len(marker) + 2]
            if after in (b"\r\n", b"--") or after[:1] in (b" ", b"\t"):
                return end
            end = body.find(marker, end + 1)
        return -1
