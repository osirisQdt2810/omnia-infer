"""The sentence model: what it is fed, and how its tokens become one vector a text. onnxruntime and
tokenizers are stood in for; the arithmetic is the worker's own."""

from __future__ import annotations

import sys
import types

import numpy
import pytest

from omnia_infer.engines.embeddings.backends.sentence_onnx.worker.embedder import SentenceEmbedder
from omnia_infer.engines.embeddings.backends.sentence_onnx.worker.pins import MODEL_FILES
from omnia_infer.engines.worker.assets.pinned_files import PinnedFiles
from omnia_infer.engines.worker.server import RequestError
from omnia_infer.library.catalog.entries.language.embeddings import EMBEDDING_MODELS


class _Tokenizer:
    """A letter is a token; every text is padded to the longest."""

    def __init__(self):
        self.said = []

    @classmethod
    def from_file(cls, path):
        cls.made = made = cls()
        made.said.append(("file", path))
        return made

    def enable_truncation(self, max_length):
        self.said.append(("at most", max_length))

    def enable_padding(self):
        self.said.append(("padded",))

    def encode_batch(self, texts):
        self.texts, longest = texts, max(map(len, texts))
        return [types.SimpleNamespace(ids=[*map(ord, t)] + [0] * (longest - len(t)),
                                      attention_mask=[1] * len(t) + [0] * (longest - len(t)))
                for t in texts]


class _Session:
    """A token's hidden state is ``(its id, 1)``; the padding's is a huge number."""

    inputs = ("input_ids", "attention_mask", "token_type_ids")

    def __init__(self, path, providers):
        self.path, self.providers, self.fed = path, providers, []

    def get_inputs(self):
        return [types.SimpleNamespace(name=name) for name in self.inputs]

    def run(self, _outputs, feeds):
        self.fed.append(feeds)
        ids = feeds["input_ids"].astype(numpy.float32)
        ids[feeds["attention_mask"] == 0] = 1e6
        return [numpy.stack([ids, numpy.ones_like(ids)], axis=-1)]


@pytest.fixture
def embedder(monkeypatch, tmp_path):
    checked, sessions = [], []

    def session(path, _options, providers):
        sessions.append(_Session(path, providers))
        return sessions[-1]

    monkeypatch.setattr(PinnedFiles, "verify", lambda self, files: checked.append(files))
    monkeypatch.setitem(sys.modules, "onnxruntime",
                        types.SimpleNamespace(InferenceSession=session,
                                              SessionOptions=types.SimpleNamespace))
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=_Tokenizer))
    made = SentenceEmbedder("all-minilm-l6-v2", tmp_path)
    made.load()
    made.checked, made.sessions = checked, sessions
    return made


def test_it_opens_the_models_own_files_and_checks_them_first(embedder, tmp_path):
    assert embedder.checked == [MODEL_FILES["all-minilm-l6-v2"]]
    (session,) = embedder.sessions
    assert session.path == str(tmp_path / "onnx" / "model.onnx")
    assert session.providers == ["CPUExecutionProvider"]
    assert _Tokenizer.made.said == [("file", str(tmp_path / "tokenizer.json")), ("at most", 256),
                                    ("padded",)]


def test_every_model_of_the_catalog_has_its_files_pinned_here():
    assert set(MODEL_FILES) == {spec.id for spec in EMBEDDING_MODELS
                                for variant in spec.variants if variant.engine == "sentence_onnx"}


def test_a_vector_is_the_mean_of_its_own_tokens_and_has_length_one(embedder):
    short, long = embedder.embed(["\x03", "\x01\x03"])  # one token beside padding, then two
    assert short == pytest.approx([3 / 10 ** 0.5, 1 / 10 ** 0.5])
    assert long == pytest.approx([2 / 5 ** 0.5, 1 / 5 ** 0.5])
    assert all(isinstance(value, float) for value in short)


def test_the_model_is_fed_only_what_it_takes(embedder, monkeypatch):
    embedder.embed(["ab"])
    assert set(embedder.sessions[0].fed[0]) == {"input_ids", "attention_mask", "token_type_ids"}
    assert not embedder.sessions[0].fed[0]["token_type_ids"].any()
    monkeypatch.setattr(_Session, "inputs", ("input_ids", "attention_mask"))
    embedder.embed(["ab"])
    assert set(embedder.sessions[0].fed[1]) == {"input_ids", "attention_mask"}


def test_how_much_it_takes_at_once(embedder):
    assert embedder.embed([]) == [] and embedder.sessions[0].fed == []
    assert len(embedder.embed(["a"] * 256)) == 256
    with pytest.raises(RequestError, match="at most 256 texts per request"):
        embedder.embed(["a"] * 257)
    embedder.embed(["b" * 5000])
    assert _Tokenizer.made.texts == ["b" * 4000]
