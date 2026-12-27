"""The pipeline on every kind of machine: which numbers it is loaded in, and where it is put. torch
and diffusers are stood in for."""

from __future__ import annotations

import sys
import threading
import types
from pathlib import Path

import pytest

from omnia_infer.engines.image.backends.diffusers.worker.generator import (
    DiffusersGenerator,
    DiffusersSettings,
)

WEIGHTS = "/weights/sdxl"


class _Pipeline:
    def __init__(self):
        self.said, self.safety_checker = [], "a second model"

    def to(self, where):
        self.said.append(where)

    def enable_model_cpu_offload(self):
        self.said.append("offload")

    def __call__(self, **asked):
        self.asked = asked
        return types.SimpleNamespace(images=["a picture", "another"])


@pytest.fixture
def diffusers(monkeypatch):
    """What was loaded: ``(source, keywords, pipeline)`` for every load."""
    loads = []

    class AutoPipelineForText2Image:
        @staticmethod
        def from_pretrained(source, **keywords):
            loads.append((source, keywords, _Pipeline()))
            return loads[-1][2]

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(float16="f16", float32="f32"))
    monkeypatch.setitem(sys.modules, "diffusers", types.SimpleNamespace(
        AutoPipelineForText2Image=AutoPipelineForText2Image))
    return loads


def _generator(**told):
    return DiffusersGenerator("sdxl-turbo", Path(WEIGHTS), DiffusersSettings(model=WEIGHTS, **told))


@pytest.mark.parametrize("options, numbers, variant, where", [
    ({"device": "nvidia"}, "f16", "fp16", "offload"),
    ({"device": "nvidia", "cpu_offload": False}, "f16", "fp16", "cuda"),
    ({"device": "rocm"}, "f16", "fp16", "offload"),
    ({"device": "rocm", "cpu_offload": False}, "f16", "fp16", "cuda"),
    ({"device": "apple"}, "f16", "fp16", "mps"),
    ({"device": "apple", "cpu_offload": False}, "f16", "fp16", "mps"),
    ({"device": "cpu"}, "f32", None, "cpu")])
def test_the_pipeline_is_loaded_for_its_device(diffusers, options, numbers, variant, where):
    _generator(**options).generate("a red cup", 512, 512)
    ((source, keywords, pipeline),) = diffusers
    assert source == WEIGHTS
    assert keywords == {"torch_dtype": numbers, "variant": variant, "use_safetensors": True}
    assert pipeline.said == [where] and pipeline.safety_checker is None


def test_it_is_loaded_once_and_draws_as_the_model_wants(diffusers):
    turbo = _generator(device="nvidia")
    assert turbo.generate("a red cup", 512, 768) == "a picture"
    assert turbo.generate("a blue cup", 256, 256) == "a picture"
    ((_, _, pipeline),) = diffusers
    assert pipeline.asked == {"prompt": "a blue cup", "width": 256, "height": 256,
                              "num_inference_steps": 4, "guidance_scale": 0.0}


@pytest.mark.parametrize("told, steps, guidance", [
    ({"steps": 30}, 30, 5.0), ({"steps": 5}, 5, 5.0), ({"steps": 30, "guidance": 3.5}, 30, 3.5),
    ({"guidance": 1.0}, 4, 1.0), ({"steps": 30, "guidance": 0.0}, 30, 0.0)])
def test_a_full_model_is_guided_unless_it_says_how_much(diffusers, told, steps, guidance):
    _generator(**told).generate("a red cup", 512, 512)
    asked = diffusers[0][2].asked
    assert (asked["num_inference_steps"], asked["guidance_scale"]) == (steps, guidance)


def test_it_takes_a_request_at_once_and_loads_nothing_before(diffusers):
    generator = _generator()
    generator.load()
    assert generator.loaded and generator.api().ready() and diffusers == []


def test_two_first_requests_load_one_pipeline(diffusers, monkeypatch):
    building, both = threading.Event(), threading.Barrier(2, timeout=10)
    generator, load = _generator(), DiffusersGenerator._load

    def slow(self):
        building.wait(0.2)
        load(self)

    def ask():
        both.wait()
        generator.generate("a red cup", 512, 512)

    monkeypatch.setattr(DiffusersGenerator, "_load", slow)
    clients = [threading.Thread(target=ask) for _ in range(2)]
    for thread in clients:
        thread.start()
    for thread in clients:
        thread.join(10)
    assert len(diffusers) == 1
