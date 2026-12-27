"""``OcrWorker``: one reader, loaded once, reading one page per request (1.6, D51).

Holds: ``RequestError``, ``OcrRequest``, ``OcrWorker``.

A request is ``POST /v1/ocr``'s multipart form: ``file`` (a PNG or JPEG image, or a PDF),
``model``, ``language`` (ISO 639-1, ``en`` by default), and for a PDF ``page`` (from 0) and
``dpi``. The reply is the page's layout (``blocks`` of ``lines`` of ``words``, each with its
``bbox`` in the page image's pixels and its ``confidence``) and its plain ``text`` in reading
order.
"""

from __future__ import annotations

import dataclasses
import threading
from typing import Any

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.ocr.worker.document import DEFAULT_DPI, DocumentError, DocumentPage
from omnia_infer.engines.ocr.worker.layout.page import PageLayout
from omnia_infer.engines.ocr.worker.readers.base import Reader


class RequestError(ValueError):
    """A request this worker refuses (no file, a bad field, a language it does not read)."""


@dataclasses.dataclass(frozen=True)
class OcrRequest:
    """One request's fields, checked."""

    data: bytes
    language: str = "en"
    page: int = 0
    dpi: int = DEFAULT_DPI

    @classmethod
    def from_form(cls, form: MultipartForm) -> "OcrRequest":
        return cls(form.files.get("file", b""),
                   (form.get("language") or "en").strip().lower(),
                   cls._integer(form, "page", 0), cls._integer(form, "dpi", DEFAULT_DPI))

    @staticmethod
    def _integer(form: MultipartForm, name: str, default: int) -> int:
        value = form.get(name).strip()
        if not value:
            return default
        try:
            return int(value)
        except ValueError:
            raise RequestError(f"{name} must be a whole number") from None


class OcrWorker:
    """The model's reader, and one page read at a time (a reader holds one model)."""

    def __init__(self, model_id: str, reader: Reader) -> None:
        self.model_id = model_id
        self.reader = reader
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.reader.loaded

    def load(self) -> None:
        self.reader.load()

    def read(self, request: OcrRequest) -> dict[str, Any]:
        """The reply for ``request``.

        Raises:
            RequestError: a language the reader does not read, or a file it cannot open.
        """
        if request.language not in self.reader.languages:
            raise RequestError(f"language {request.language!r} is not read by {self.model_id} "
                               f"here; it reads: {', '.join(self.reader.languages)}")
        try:
            page = DocumentPage.open(request.data, request.page, request.dpi)
        except DocumentError as exc:
            raise RequestError(str(exc)) from exc
        with self._lock:
            lines = self.reader.read(page.image, request.language)
        layout = PageLayout.of(lines)
        width, height = page.image.size
        return {"object": "ocr.page", "model": self.model_id, "reader": self.reader.name,
                "language": request.language, "page": page.index, "pages": page.pages,
                "dpi": page.dpi, "width": width, "height": height, "text": layout.text,
                "blocks": layout.blocks()}
