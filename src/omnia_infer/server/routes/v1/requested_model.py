"""The ``model`` a request names, read without decoding more than it must."""

from __future__ import annotations

import json

from omnia_infer.forms import FormError, MultipartForm


class RequestedModel:
    """Reads the ``model`` field of a JSON body or of a multipart form (a transcription)."""

    @staticmethod
    def of(body: bytes, content_type: str = "") -> str:
        """The ``model`` a request names: a JSON body's, or a multipart form's; "" for none."""
        if MultipartForm.is_multipart(content_type):
            try:
                return MultipartForm.parse(content_type, body, fields_only=True).get("model")
            except FormError:
                return ""
        try:
            data = json.loads(body) if body else {}
        except ValueError:
            return ""
        return str(data.get("model") or "") if isinstance(data, dict) else ""
