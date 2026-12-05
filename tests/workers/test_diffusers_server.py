"""The image worker over HTTP, with stand-ins for torch and diffusers."""

from __future__ import annotations

import base64
import sys
import types

import pytest
from fastapi.testclient import TestClient

from omnia_infer.workers.diffusers_server import DiffusersServer
from omnia_infer.workers.images import ImagePipeline


class FakeImage:
    def save(self, buffer, format):
        buffer.write(f"{format} image".encode())


class FakePipeline:
    built: list = []

    def __init__(self, model_id, **kwargs):
        self.model_id, self.kwargs, self.placed, self.calls = model_id, kwargs, [], []
        self.safety_checker = object()

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.built.append(cls(model_id, **kwargs))
        return cls.built[-1]

    def to(self, device):
        self.placed.append(device)

    def enable_model_cpu_offload(self):
        self.placed.append("offload")

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if "boom" in kwargs["prompt"]:
            raise RuntimeError("out of memory")
        return types.SimpleNamespace(images=[FakeImage()])


@pytest.fixture
def fakes(monkeypatch):
    FakePipeline.built = []
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(float16="fp16",
                                                                    float32="fp32"))
    monkeypatch.setitem(sys.modules, "diffusers",
                        types.SimpleNamespace(AutoPipelineForText2Image=FakePipeline))
    return FakePipeline


def _client(**kwargs):
    return TestClient(DiffusersServer(ImagePipeline("sdxl-turbo", **kwargs)).app())


def test_it_is_up_before_the_pipeline_loads_and_loads_once(fakes):
    client = _client()
    assert client.get("/health").json() == {"ok": True, "loaded": False}
    for _ in range(2):
        r = client.post("/v1/images/generations", json={"prompt": "a cat", "size": "1023x700"})
        assert r.status_code == 200
    assert base64.b64decode(r.json()["data"][0]["b64_json"]) == b"PNG image"
    assert client.get("/health").json() == {"ok": True, "loaded": True}
    (pipeline,) = fakes.built
    assert pipeline.kwargs == {"torch_dtype": "fp16", "variant": "fp16", "use_safetensors": True}
    assert pipeline.placed == ["offload"] and pipeline.safety_checker is None
    assert pipeline.calls[0] == {"prompt": "a cat", "width": 1016, "height": 696,
                                 "num_inference_steps": 4, "guidance_scale": 0.0}


def test_a_cpu_runs_fp32_on_the_cpu_and_more_steps_guide(fakes):
    _client(backend="cpu", steps=30).post("/v1/images/generations", json={"prompt": "a cat"})
    (pipeline,) = fakes.built
    assert pipeline.kwargs["torch_dtype"] == "fp32" and pipeline.kwargs["variant"] is None
    assert pipeline.placed == ["cpu"] and pipeline.calls[0]["guidance_scale"] == 5.0


def test_an_empty_prompt_is_a_400_and_a_failure_a_500(fakes):
    client = _client()
    r = client.post("/v1/images/generations", json={"prompt": "  "})
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request"
    r = client.post("/v1/images/generations", json={"prompt": "boom"})
    assert r.status_code == 500
    assert r.json()["error"] == {"message": "image generation failed: out of memory",
                                 "type": "engine_error"}


@pytest.mark.parametrize("size, expected", [("512x512", (512, 512)), ("nonsense", (1024, 1024)),
                                            ("100x100", (256, 256))])
def test_a_size_is_read_rounded_and_never_refused(size, expected):
    assert DiffusersServer._size(size) == expected
