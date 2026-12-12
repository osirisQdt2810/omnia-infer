"""The local tokenizer against vLLM (0.19, D32): every recorded ``/tokenize`` body
(``contracts/conformance/kv/v1/tokenizer/``) run through the routing process's own pipeline (the
model's template rendered, the PrefixStore, HF ``tokenizers``) gives exactly vLLM's ``tokens``;
a body it cannot render (a list of content parts) is the engine's. The vectors name their
tokenizer files by sha256; the test runs where matching files are found under the directory the
hidden ``OMNIA_INFER_TOKENIZER_FILES`` names (``<repo with -- for />/<file>``), as the live check
does, and is skipped elsewhere. (0.17's ``chat_with_tools`` names no files: its body was stored
with its keys sorted, so the order its template dumped the tool in is not in the vector.)"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path

import pytest

from omnia_infer.inference.serving.prompts.files import TokenizerFiles
from omnia_infer.inference.serving.prompts.local import (
    LocalTokenizer,
    TokenizeJob,
    TokenizeResult,
)
from omnia_infer.inference.serving.prompts.render import Unsupported

VECTORS = sorted((Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "kv"
                  / "v1" / "tokenizer").glob("*.json"))
ROOT = os.environ.get("OMNIA_INFER_TOKENIZER_FILES", "")


def _files(vector: dict):
    named = vector.get("tokenizer")
    if not ROOT or named is None:
        return None
    directory = Path(ROOT) / named["repo"].replace("/", "--")
    for name, digest in named["files"].items():
        path = directory / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            return None
    return TokenizerFiles.of(directory)


@pytest.mark.parametrize("path", VECTORS, ids=lambda p: p.stem)
def test_the_local_pipeline_tokenises_as_vllm(path):
    pytest.importorskip("tokenizers")
    vector = json.loads(path.read_text(encoding="utf-8"))
    files = _files(vector)
    if files is None:
        pytest.skip("its tokenizer files are not here")
    body = vector["tokenize"]
    route = "/v1/chat/completions" if "messages" in body else "/v1/completions"
    tokenizer = LocalTokenizer(files)
    for inline in (1 << 20, 64):  # whole, and through the store (a partial, then populated)
        job = TokenizeJob(files, vector["model"], route, json.dumps(body).encode(),
                          vector["block_tokens"], inline_chars=inline)
        if any(isinstance(m.get("content"), list) for m in body.get("messages", [])):
            with pytest.raises(Unsupported):  # the engine's: content parts
                tokenizer.result(job)
            return
        result = tokenizer.result(job)
        if result.status == "partial":
            tokenizer.result(dataclasses.replace(job, populate=True))
            result = tokenizer.result(job)
        assert result.status == "ok", result.detail
        assert result.prompt_tokens == len(vector["tokens"])
        assert result.digest == TokenizeResult.digest_of(vector["tokens"])
