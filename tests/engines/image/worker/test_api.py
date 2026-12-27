"""``POST /v1/images/generations``, the same for every engine that draws."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from omnia_infer.engines.image.worker.base import ImageGenerator
from omnia_infer.engines.worker.server import RequestError


class _Picture:
    def __init__(self, *drawn):
        self.drawn = drawn

    def save(self, buffer, format):  # noqa: A002 - Pillow's own name
        buffer.write(f"{format} {self.drawn}".encode())


class Sketch(ImageGenerator):
    """Draws what it was asked for, or runs out of memory."""

    loaded = True

    def load(self) -> None: ...

    def generate(self, prompt, width, height):
        if prompt == "too big":
            raise MemoryError("the card is full")
        return _Picture(prompt, width, height)


def _ask(body, path="/v1/images/generations"):
    sent = body if isinstance(body, bytes) else json.dumps(body).encode()
    return Sketch("m", Path(".")).api().handle("POST", path, {}, sent)


@pytest.mark.parametrize("size, drawn", [
    (None, (1024, 1024)), ("512x768", (512, 768)), ("300X300", (296, 296)), ("8x5000", (256, 5000)),
    ("large", (1024, 1024)), ("512", (1024, 1024)), (3, (1024, 1024))])
def test_a_picture_comes_back_as_png_in_the_size_the_model_can_draw(size, drawn):
    asked = {"prompt": "a red cup"} | ({} if size is None else {"size": size})
    status, payload, kind = _ask(asked)
    assert (status, kind) == (200, "application/json")
    reply = json.loads(payload)
    assert reply.pop("data") == [{"b64_json": base64.b64encode(
        f"PNG {('a red cup', *drawn)}".encode()).decode()}] and reply == {"created": 0}


@pytest.mark.parametrize("body, said", [
    (b"{", "the request body must be JSON"), (b"[1]", "the request body must be a JSON object"),
    (b"", "prompt is required"), ({"prompt": "  "}, "prompt is required"),
    ({"prompt": 3}, "prompt is required"),
    ({"prompt": "too big"}, "image generation failed: the card is full")])
def test_a_request_it_cannot_serve_is_refused_and_says_why(body, said):
    with pytest.raises(RequestError) as refused:
        _ask(body)
    assert str(refused.value) == said


def test_another_route_is_refused():
    with pytest.raises(RequestError, match="no route for POST /v1/images/edits"):
        _ask({"prompt": "a"}, "/v1/images/edits")
