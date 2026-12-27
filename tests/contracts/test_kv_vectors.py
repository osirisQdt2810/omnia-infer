"""The KV events' semantic vectors (D16, D25, D26), ``contracts/conformance/kv/v1/``: ``keys/``
(a prompt's tokens to its block keys), and, as they are added, what a request asks the engine
to tokenise (``render/``), what the engine answered (``tokenizer/``) and how a stream of batches
reads in the router's index (``streams/``). Any reader must reproduce each bit for bit; the keys
and the streams are replayed on both implementations (D43), the native one skipped where
``omnia_infer_kv`` is not installed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnia_infer.inference.engines.kv.keys import BlockKeys
from omnia_infer.inference.serving.prompts.engine import TokenizeCall
from tests.helpers import KV_IMPLEMENTATIONS, kv_index, use_kv

VECTORS = Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "kv" / "v1"
KEYS = sorted((VECTORS / "keys").glob("*.json"))
RENDER = sorted((VECTORS / "render").glob("*.json"))
TOKENIZER = sorted((VECTORS / "tokenizer").glob("*.json"))


@pytest.mark.parametrize("implementation", KV_IMPLEMENTATIONS)
@pytest.mark.parametrize("path", KEYS, ids=lambda p: p.stem)
def test_each_prompt_keys_as_its_vector(path, implementation, monkeypatch):
    use_kv(implementation, monkeypatch)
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


@pytest.mark.parametrize("implementation", KV_IMPLEMENTATIONS)
@pytest.mark.parametrize("path", TOKENIZER, ids=lambda p: p.stem)
def test_each_recorded_tokenize_answer_keys_as_its_vector(path, implementation, monkeypatch):
    """Recorded live (vLLM 0.16): the tokens its ``/tokenize`` answered, read as the router reads
    them, key as the engine's stored blocks did."""
    use_kv(implementation, monkeypatch)
    vector = json.loads(path.read_text(encoding="utf-8"))
    tokens = TokenizeCall.tokens(json.dumps({"tokens": vector["tokens"]}).encode())
    keys = BlockKeys.of(vector["model"], vector["block_tokens"], tokens)
    assert [BlockKeys.hex(k) for k in keys] == vector["keys"]
    assert vector["tokenize"]["model"] == vector["model"]


def test_there_are_recorded_tokenizer_vectors_of_three_families():
    """0.17's six (Qwen2.5), and 0.19's twelve bodies per model (Qwen2.5, Qwen3, Phi-3.5)."""
    vectors = [json.loads(p.read_text(encoding="utf-8")) for p in TOKENIZER]
    models = {v["model"] for v in vectors}
    assert len(models) >= 3 and all(sum(v["model"] == m for v in vectors) >= 12
                                    for m in models)


STREAMS = sorted((VECTORS / "streams").glob("*.jsonl"))


class _Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.mark.parametrize("implementation", KV_IMPLEMENTATIONS)
@pytest.mark.parametrize("path", STREAMS, ids=lambda p: p.stem)
def test_each_stream_reads_in_the_index_as_its_vector(path, implementation, monkeypatch):
    """Batches applied as the coordinator applies them (``KvFeed.apply``), then what one run
    holds of a request's blocks: ``[leading blocks, tier-weighted value]``."""
    from omnia_infer.inference.engines.kv.events import KV_WIRE, ReplicaKvEvents
    from omnia_infer.inference.serving.kv_feed import KvFeed

    clock = _Clock()
    index, feed = kv_index(implementation, monkeypatch, clock), KvFeed(lambda: ())
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        step = json.loads(line)
        if "apply" in step:
            run = KV_WIRE.decode(ReplicaKvEvents, step["apply"])
            feed.apply(index, run, run.model)
        elif "speculate" in step:
            index.speculate("r#1/1", [BlockKeys.parse(k) for k in step["speculate"]])
        elif "advance" in step:
            clock.now += step["advance"]
        else:
            got = index.run("r#1/1", [BlockKeys.parse(k) for k in step["run"]])
            assert list(got) == step["expect"], line
