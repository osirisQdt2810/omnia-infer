"""``OcrApi``: ``POST /v1/ocr`` (a multipart form: a page's image or a PDF), the same for every
engine that reads pages."""

from __future__ import annotations

from typing import Mapping

from omnia_infer.engines.ocr.worker.base import PageReader
from omnia_infer.engines.ocr.worker.reading import OcrRequest, PageReading
from omnia_infer.engines.worker.server import Reply, WorkerApi, as_json


class OcrApi(WorkerApi):
    def __init__(self, worker: PageReader) -> None:
        super().__init__(worker)
        self.reading = PageReading(worker)

    def routes(self):
        return {"POST /v1/ocr": self.ocr}

    def ocr(self, headers: Mapping[str, str], body: bytes) -> Reply:
        return as_json(self.reading.read(OcrRequest.from_form(self.form(headers, body))))
