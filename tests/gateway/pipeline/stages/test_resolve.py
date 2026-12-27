"""``Resolve``: the model and the mode a request names, in a JSON body, a form, or its header; and,
in one process, whom it asks."""

from __future__ import annotations

import httpx
import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.errors import BadRequest
from omnia_infer.gateway.pipeline.exchange import UpstreamCall
from omnia_infer.gateway.pipeline.stages.resolve import ModelsHere, Resolve


class TestTheModeHeader:
    def test_it_names_a_mode_whatever_its_case(self):
        assert Resolve.mode_named({"x-omnia-mode": "GPU"}) is Mode.GPU
        assert Resolve.mode_named({"x-omnia-mode": " cpu "}) is Mode.CPU

    def test_absent_or_empty_is_no_mode(self):
        assert Resolve.mode_named({}) is None
        assert Resolve.mode_named({"x-omnia-mode": ""}) is None

    def test_anything_else_is_a_bad_request(self):
        with pytest.raises(BadRequest, match="X-Omnia-Mode must be") as refused:
            Resolve.mode_named({"x-omnia-mode": "tpu"})
        assert refused.value.status == 400


def test_the_model_a_body_names():
    form = httpx.Request("POST", "http://x", files={"file": b"RIFF"}, data={"model": "whisper"})
    assert Resolve.model_named(form.read(), form.headers["content-type"]) == "whisper"
    assert Resolve.model_named(b"not a form", "multipart/form-data; boundary=b") == ""
    assert Resolve.model_named(b'{"model": "qwen", "messages": []}') == "qwen"
    for body in (b"", b"{}", b"[1]", b"not json", b'{"model": null}'):
        assert Resolve.model_named(body) == ""


async def test_the_directory_here_is_asked_with_what_the_request_names():
    asked = []

    class Directory:
        def resolve(self, kind, model_id, mode):
            asked.append((kind, model_id, mode))
            return ModelRef("qwen", Mode.GPU)

    ref = await Resolve(ModelsHere(Directory())).model_of(UpstreamCall(
        "text", "POST", "/v1/completions", b'{"model": "qwen"}', {"X-OMNIA-mode": "gpu"}))
    assert ref == ModelRef("qwen", Mode.GPU) and asked == [("text", "qwen", Mode.GPU)]
