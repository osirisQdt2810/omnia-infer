"""``OnnxFile``: opened on the processor, with as many threads as it is told."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from omnia_infer.engines.worker.runtimes.onnx import OnnxFile


@pytest.mark.parametrize("threads, said", [(0, {}), (4, {"intra_op_num_threads": 4,
                                                          "inter_op_num_threads": 4})])
def test_it_is_opened_on_the_processor(monkeypatch, threads, said):
    opened = []
    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(
        SessionOptions=types.SimpleNamespace,
        InferenceSession=lambda path, options, providers: opened.append(
            (path, vars(options), providers)) or "session"))

    assert OnnxFile(Path("/w/model.onnx"), threads).on_the_processor() == "session"
    assert opened == [(str(Path("/w/model.onnx")), said, ["CPUExecutionProvider"])]
