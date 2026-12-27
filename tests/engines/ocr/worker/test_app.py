"""``OcrApp``: ``POST /v1/ocr`` to the worker, every other request refused; ``parse_args``."""

from __future__ import annotations

import json

import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.ocr.worker.app import OcrApp, parse_args
from omnia_infer.engines.ocr.worker.reading import OcrWorker
from omnia_infer.engines.worker.server import RequestError
from tests.engines.ocr.worker.conftest import FakeReader


def _app(loaded: bool = True) -> OcrApp:
    reader = FakeReader()
    reader.done = loaded
    return OcrApp(OcrWorker("pp-ocrv6-small", reader))


def _multipart(**fields) -> tuple[dict, bytes]:
    content_type, body = MultipartForm({k: [str(v)] for k, v in fields.items()},
                                       {"file": b"%PDF-1.7"}).encode()
    return {"content-type": content_type}, body


def test_a_page_is_read(opened):
    headers, body = _multipart(model="pp-ocrv6-small", page=2)
    status, reply, content_type = _app().handle("POST", "/v1/ocr", headers, body)
    assert (status, content_type) == (200, "application/json")
    assert json.loads(reply)["text"] == "Hello" and opened[0][1] == 2


@pytest.mark.parametrize("method, path", [("GET", "/v1/ocr"), ("POST", "/v1/embeddings")])
def test_another_route_is_refused(method, path):
    with pytest.raises(RequestError, match="no route"):
        _app().handle(method, path, {}, b"")


def test_nothing_is_read_while_loading():
    assert not _app(loaded=False).ready()
    with pytest.raises(RequestError, match="still loading"):
        _app(loaded=False).handle("POST", "/v1/ocr", {}, b"")


def test_a_body_that_is_no_form_is_refused():
    with pytest.raises(RequestError):
        _app().handle("POST", "/v1/ocr", {"Content-Type": "application/json"}, b"{}")


def test_the_command_line():
    namespace = parse_args(["--model-dir", "/m", "--model-id", "x", "--port", "9",
                            "--reader", "model"])
    assert (namespace.model_dir, namespace.model_id, namespace.reader) == ("/m", "x", "model")
    assert parse_args(["--model-dir", "/m", "--model-id", "x", "--port", "9"]).reader == "auto"
