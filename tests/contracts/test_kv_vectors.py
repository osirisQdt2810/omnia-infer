"""The KV events' semantic vectors (D16, D25, D26), ``contracts/conformance/kv/v1/``: ``keys/``
(a prompt's tokens to its block keys), and, as they are added, what a request asks the engine
to tokenise (``render/``), what the engine answered (``tokenizer/``) and how a stream of batches
reads in the router's index (``streams/``). Any reader must reproduce each bit for bit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnia_infer.inference.engines.kv import BlockKeys
from omnia_infer.inference.serving.replicas.tokens import TokenizeCall

VECTORS = Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "kv" / "v1"
KEYS = sorted((VECTORS / "keys").glob("*.json"))
RENDER = sorted((VECTORS / "render").glob("*.json"))
TOKENIZER = sorted((VECTORS / "tokenizer").glob("*.json"))


@pytest.mark.parametrize("path", KEYS, ids=lambda p: p.stem)
def test_each_prompt_keys_as_its_vector(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    keys = BlockKeys.of(vector["model"], vector["block_tokens"], vector["tokens"])
    assert [BlockKeys.hex(k) for k in keys] == vector["keys"]


def test_the_key_vectors_cover_the_rules():
    assert {p.stem for p in KEYS} >= {"two_blocks", "partial_tail", "shorter_than_a_block",
                                      "other_model", "id_out_of_range"}


@pytest.mark.parametrize("path", RENDER, ids=lambda p: p.stem)
def test_each_request_asks_the_engine_as_its_vector(path):
    vector = json.loads(path.read_text(encoding="utf-8"))
    body = (vector["body_text"].encode() if "body_text" in vector
            else json.dumps(vector["body"]).encode())
    asked = TokenizeCall.body(vector["path"], body, vector["model"])
    assert (None if asked is None else json.loads(asked)) == vector["tokenize"]


def test_the_render_vectors_cover_the_rules():
    assert {p.stem for p in RENDER} >= {"chat_defaults", "chat_template_fields",
                                        "chat_image_part", "completion_prompt",
                                        "completion_prompt_list", "embeddings"}
