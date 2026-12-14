"""The chat-template vectors (0.19, D32): each public model's own template, and generic
``/tokenize`` bodies rendered by vLLM 0.16's own code (``scripts/contracts/record_templates.py``),
replayed through the local renderer: the same text for every case vLLM renders, an error for every
case it refuses, and the same content format. No tokenizer files are needed: the template and the
special tokens travel in the vector."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnia_infer.inference.serving.prompts.render import ChatTemplate, Unsupported

jinja2 = pytest.importorskip("jinja2")

VECTORS = sorted((Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "kv"
                  / "v1" / "templates").glob("*.json"))


def test_there_are_template_vectors_for_four_families():
    assert len(VECTORS) >= 4


@pytest.mark.parametrize("path", VECTORS, ids=lambda p: p.stem)
def test_each_case_renders_as_vllm_rendered_it(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    template = ChatTemplate(vector["template"], vector["special"])
    assert template.content_format == vector["content_format"]
    for case in vector["cases"]:
        if case.get("error"):
            with pytest.raises((Unsupported, jinja2.TemplateError)):
                template.render(case["tokenize"])
        else:
            assert template.render(case["tokenize"]) == case["rendered"], case["name"]


def test_the_vectors_cover_rendering_and_refusing():
    cases = [c for path in VECTORS for c in json.loads(path.read_text("utf-8"))["cases"]]
    assert any(c.get("error") for c in cases) and sum("rendered" in c for c in cases) > 30
    assert {c["name"] for c in cases} >= {"tools", "continue_final_message", "kwargs",
                                          "tool_call_and_result"}
