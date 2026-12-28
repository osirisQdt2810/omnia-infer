"""``GgufHeader``: a GGUF file's metadata read from its header with the stdlib alone: scalars,
strings and arrays (a per-layer list among them), the ``tokenizer.*`` keys read past and dropped;
a file that is no GGUF, or is cut short, refused; each file read once."""

from __future__ import annotations

import io
import os

import pytest

from omnia_infer.engines.text.backends.llamacpp.gguf_header import GgufError, GgufHeader
from tests.helpers import GEMMA4_GGUF, gguf_bytes, write_gguf


def _parse(metadata: dict, **kwargs) -> GgufHeader:
    return GgufHeader.parse(io.BytesIO(gguf_bytes(metadata, **kwargs)))


def test_it_reads_scalars_strings_and_per_layer_arrays():
    header = _parse(GEMMA4_GGUF)
    assert header.architecture == "gemma4"
    assert header.arch_value("block_count") == 30
    assert header.arch_value("attention.head_count_kv")[:6] == [8, 8, 8, 8, 8, 2]
    assert header.arch_value("attention.sliding_window_pattern")[5] is False
    assert header.context_length() == 262144


def test_a_large_whole_number_and_a_float_are_read():
    header = _parse({"general.architecture": "x", "x.big": 1 << 40, "x.eps": 0.5})
    assert (header.arch_value("big"), header.arch_value("eps")) == (1 << 40, 0.5)


def test_the_tokenizer_is_read_past_and_not_kept():
    header = _parse({"general.architecture": "qwen3",
                     "tokenizer.ggml.tokens": ["a", "bb", "ccc"],
                     "tokenizer.ggml.token_type": [1, 2, 3],
                     "tokenizer.ggml.model": "gpt2",
                     "qwen3.context_length": 40960})
    assert not any(key.startswith("tokenizer.") for key in header.metadata)
    assert header.context_length() == 40960


def test_a_missing_or_odd_context_length_is_zero():
    assert _parse({"general.architecture": "x"}).context_length() == 0
    assert _parse({"general.architecture": "x", "x.context_length": "long"}).context_length() == 0


@pytest.mark.parametrize("data, says", [
    (b"GGML" + bytes(20), "not a GGUF file"),
    (gguf_bytes({"a": 1}, version=1), "version 1"),
    (gguf_bytes({"general.architecture": "qwen3"})[:-3], "cut short"),
])
def test_a_file_that_is_no_gguf_or_is_cut_short_is_refused(data, says):
    with pytest.raises(GgufError, match=says):
        GgufHeader.parse(io.BytesIO(data))


def test_each_file_is_read_once_until_it_changes(tmp_path, monkeypatch):
    path = write_gguf(tmp_path / "m.gguf", {"general.architecture": "x", "x.context_length": 8})
    parsed = []
    real = GgufHeader.parse.__func__

    def counting(cls, stream):
        parsed.append(1)
        return real(cls, stream)

    monkeypatch.setattr(GgufHeader, "parse", classmethod(counting))
    assert GgufHeader.read(path).context_length() == 8
    assert GgufHeader.read(path).context_length() == 8
    assert len(parsed) == 1
    before = path.stat()
    write_gguf(path, {"general.architecture": "x", "x.context_length": 4096})
    # A replaced file has a newer mtime. Make it explicit: on Windows two writes inside one test
    # can share a timestamp, and the header here keeps the same size.
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    assert GgufHeader.read(path).context_length() == 4096
    assert len(parsed) == 2
