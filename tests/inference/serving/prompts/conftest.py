"""The synthetic tokenizer files (``tests/fakes/tokenizer_files.py``), built once a session; the
tests that need them are skipped without the ``[kv]`` extra."""

from __future__ import annotations

import pytest

from omnia_infer.inference.serving.prompts.files import TokenizerFiles
from tests.fakes.tokenizer_files import build


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    pytest.importorskip("tokenizers")
    pytest.importorskip("jinja2")
    root = tmp_path_factory.mktemp("tokenizers")
    return {kind: TokenizerFiles.of(build(kind, root / kind))
            for kind in ("byte_level", "metaspace")}


@pytest.fixture()
def byte_level(built) -> TokenizerFiles:
    return built["byte_level"]


@pytest.fixture()
def metaspace(built) -> TokenizerFiles:
    return built["metaspace"]
