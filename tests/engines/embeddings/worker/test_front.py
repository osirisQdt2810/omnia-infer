"""``POST /v1/embeddings``, the same for every engine that turns texts into vectors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnia_infer.engines.embeddings.worker.base import Embedder
from omnia_infer.engines.worker.server import RequestError


class Lengths(Embedder):
    """A text's vector is its length, and a half."""

    loaded = True

    def load(self) -> None: ...

    def embed(self, texts):
        if "too much" in texts:
            raise RequestError("at most 1 text per request")
        return [[float(len(text)), 0.5] for text in texts]


def _ask(body, path="/v1/embeddings"):
    sent = body if isinstance(body, bytes) else json.dumps(body).encode()
    return Lengths("m", Path(".")).front().handle("POST", path, {}, sent)


def test_every_text_gets_its_vector_in_the_order_sent():
    status, payload, kind = _ask({"model": "m", "input": ["one", "three"]})
    assert (status, kind) == (200, "application/json")
    assert json.loads(payload) == {"object": "list", "model": "m", "data": [
        {"index": 0, "embedding": [3.0, 0.5], "object": "embedding"},
        {"index": 1, "embedding": [5.0, 0.5], "object": "embedding"}]}


@pytest.mark.parametrize("body, vectors", [({"input": "one"}, 1), ({"input": []}, 0),
                                           ({"input": [""]}, 1)])
def test_one_text_needs_no_list_and_no_text_no_vector(body, vectors):
    _, payload, _ = _ask(body, path="/v1/embeddings/")
    assert len(json.loads(payload)["data"]) == vectors


@pytest.mark.parametrize("body, said", [
    (b"{", "the request body must be JSON"), (b"[1]", "the request body must be a JSON object"),
    (b"null", "the request body must be a JSON object"),
    (b"", "input must be a string or a list of strings"),
    ({"input": 3}, "input must be a string or a list of strings"),
    ({"input": ["a", 3]}, "input must be a string or a list of strings"),
    ({"input": ["too much"]}, "at most 1 text per request")])
def test_a_request_it_cannot_serve_is_refused_and_says_why(body, said):
    with pytest.raises(RequestError) as refused:
        _ask(body)
    assert str(refused.value) == said


def test_another_route_is_refused():
    with pytest.raises(RequestError, match="no route for POST /v1/rerank"):
        _ask({"input": "one"}, "/v1/rerank")
