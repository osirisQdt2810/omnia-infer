"""``Qwen3MlpQmv4``, the optimisation ``qwen3.qmv4_mlp``: qmv4 on a Qwen3 model's MLP only; it
registers itself and shares qmv4 with the op's own binding."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx.core")

from mlx_fakes import Dispatcher, Kernel, Model  # noqa: E402
from omnia_ext_mlx.models.qwen3.mlp import Qwen3MlpQmv4  # noqa: E402
from omnia_ext_mlx.ops.qmv4.layer import ExtQuantizedLinear  # noqa: E402
from omnia_ext_mlx.runtime.registry import discovered  # noqa: E402


def test_only_the_mlp_is_swapped():
    model = Model()

    assert Qwen3MlpQmv4().swap(model, Dispatcher(Kernel())) == 1
    assert isinstance(model.layers[0].mlp.gate_proj, ExtQuantizedLinear)
    assert not isinstance(model.layers[0].q_proj, ExtQuantizedLinear)


def test_a_model_naming_it_runs_it_instead_of_the_op_s_own_binding():
    found = discovered().resolve(("qmv4",), {"qwen3.qmv4_mlp": {"impl": "metal_v1"}})

    assert [type(extension) for extension in found] == [Qwen3MlpQmv4]
    assert Qwen3MlpQmv4.ops == ("qmv4",)
