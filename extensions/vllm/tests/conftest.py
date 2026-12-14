"""``pytest extensions/vllm/tests`` from a checkout: ``omnia_ext_vllm`` and ``omnia_kernels``
import from their ``src`` folders; ``vllm`` itself is a fake (:func:`fake_vllm`)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
for folder in (_ROOT / "extensions" / "kernels" / "src", _ROOT / "extensions" / "vllm" / "src"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


@pytest.fixture
def fake_vllm(monkeypatch):
    """``vllm.model_executor.custom_op.CustomOp`` whose ``register_oot`` records its calls."""
    calls = []

    class CustomOp:
        @classmethod
        def register_oot(cls, op_cls=None, name=None):
            calls.append((op_cls, name))
            return op_cls

    module = types.ModuleType("vllm.model_executor.custom_op")
    module.CustomOp = CustomOp
    for name, value in (("vllm", types.ModuleType("vllm")),
                        ("vllm.model_executor", types.ModuleType("vllm.model_executor")),
                        ("vllm.model_executor.custom_op", module)):
        monkeypatch.setitem(sys.modules, name, value)
    return calls
