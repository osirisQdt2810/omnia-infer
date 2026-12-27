"""``OcrWorker`` and ``OcrRequest``: a request's fields checked, a language the reader does not
read refused, and the reply's shape, over a fake reader and a fake page."""

from __future__ import annotations

import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.ocr.worker.reading import OcrRequest, OcrWorker, RequestError


def _form(**fields) -> MultipartForm:
    files = {"file": fields.pop("file", b"%PDF-1.7")}
    return MultipartForm({k: [str(v)] for k, v in fields.items()}, files)


class TestOcrRequest:
    def test_defaults(self):
        assert OcrRequest.from_form(_form()) == OcrRequest(b"%PDF-1.7", "en", 0, 200)

    def test_fields_are_read(self):
        request = OcrRequest.from_form(_form(language=" VI ", page="2", dpi="300"))
        assert (request.language, request.page, request.dpi) == ("vi", 2, 300)

    def test_a_page_that_is_no_number_is_refused(self):
        with pytest.raises(RequestError, match="page must be a whole number"):
            OcrRequest.from_form(_form(page="two"))


class TestOcrWorker:
    def test_it_loads_its_reader(self, fake_reader):
        worker = OcrWorker("pp-ocrv6-small", fake_reader)
        assert not worker.loaded
        worker.load()
        assert worker.loaded

    def test_the_reply_is_the_page_s_layout_and_text(self, opened, fake_reader):
        reader = fake_reader
        reply = OcrWorker("pp-ocrv6-small", reader).read(OcrRequest(b"%PDF", "en", 1, 150))
        assert opened == [(b"%PDF", 1, 150)]
        assert reader.read_with[0][1] == "en"
        assert {k: v for k, v in reply.items() if k != "blocks"} == {
            "object": "ocr.page", "model": "pp-ocrv6-small", "reader": "fake",
            "language": "en", "page": 1, "pages": 3, "dpi": 150, "width": 850,
            "height": 1100, "text": "Hello"}
        assert reply["blocks"] == [{"bbox": [10, 20, 60, 40], "confidence": 0.98, "lines": [
            {"text": "Hello", "bbox": [10, 20, 60, 40], "confidence": 0.98,
             "words": [{"text": "Hello", "bbox": [10, 20, 60, 40], "confidence": 0.98}]}]}]

    def test_a_language_the_reader_does_not_read_is_refused_before_the_file_is_opened(
            self, opened, fake_reader):
        with pytest.raises(RequestError, match="'vi' is not read by m here; it reads: en"):
            OcrWorker("m", fake_reader).read(OcrRequest(b"x", "vi"))
        assert opened == []

    def test_a_file_it_cannot_open_is_a_request_error(self, opened, fake_reader):
        with pytest.raises(RequestError, match="not an image"):
            OcrWorker("m", fake_reader).read(OcrRequest(b"bad"))
