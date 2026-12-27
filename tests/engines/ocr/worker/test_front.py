"""``OcrFront``: ``POST /v1/ocr``, the same for every engine that reads pages."""

from __future__ import annotations

import json

import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.worker.server import RequestError


def _ask(reader, headers=None, body=b"", path="/v1/ocr", **fields):
    if headers is None:
        content_type, body = MultipartForm({k: [str(v)] for k, v in fields.items()},
                                           {"file": b"%PDF-1.7"}).encode()
        headers = {"content-type": content_type}
    return reader.front().handle("POST", path, headers, body)


def test_a_page_is_read(opened, fake_reader):
    status, reply, content_type = _ask(fake_reader, model="pp-ocrv6-small", page=2)
    assert (status, content_type) == (200, "application/json")
    assert json.loads(reply)["text"] == "Hello" and opened[0][1] == 2


def test_another_route_is_refused(fake_reader):
    with pytest.raises(RequestError, match="no route for POST /v1/embeddings"):
        _ask(fake_reader, path="/v1/embeddings")


def test_a_body_that_is_no_form_is_refused(fake_reader):
    with pytest.raises(RequestError):
        _ask(fake_reader, {"Content-Type": "application/json"}, b"{}")
