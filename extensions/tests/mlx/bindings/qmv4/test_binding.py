"""``Qmv4Linear``, the optimisation ``qmv4``: it swaps every 4-bit quantised linear the
dispatcher has a kernel for, and the model's options pick the implementation (mlx-lm faked)."""

from __future__ import annotations

import logging

import pytest

pytest.importorskip("mlx.core")

from omnia_ext.base import EngineContext  # noqa: E402
from omnia_ext.guard import VersionGuard  # noqa: E402
from omnia_ext.kernels.dispatch import DeviceInfo  # noqa: E402
from omnia_ext.kernels.registry import OpRegistry  # noqa: E402
from omnia_ext.mlx.base import REGISTRY  # noqa: E402
from omnia_ext.mlx.bindings.qmv4.binding import Qmv4Linear  # noqa: E402
from omnia_ext.mlx.bindings.qmv4.layer import ExtQuantizedLinear  # noqa: E402

from tests.mlx.fakes import Dispatcher, Kernel, Model  # noqa: E402


@pytest.fixture
def made(fake_mlx_lm, monkeypatch):
    """The dispatchers each apply builds; its loader patch sees a tested mlx-lm."""
    import omnia_ext.mlx.base as optimisation
    from omnia_ext.mlx.patches.model_loader import LoadPatch

    tested = sorted(VersionGuard.of("mlx", "mlx-lm").tested)[0]
    made = []

    class OnTestedMlxLm(LoadPatch):
        def __init__(self, swap, *, name=""):
            super().__init__(swap, name=name,
                             guard=VersionGuard("mlx-lm", frozenset({tested}),
                                                version=lambda package: tested))

    def recording(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    real = optimisation.Dispatcher
    monkeypatch.setattr(optimisation, "LoadPatch", OnTestedMlxLm)
    monkeypatch.setattr(optimisation, "Dispatcher", recording)
    return made


def _apply(made, config):
    ctx = EngineContext("mlx", OpRegistry.default(), DeviceInfo("metal", "apple-m4"))
    on = Qmv4Linear().apply(ctx, config)
    return on, made[-1]


def _choice(dispatcher):
    selection = dispatcher.select("qmv4", "bfloat16", (1, 1024, 2560),
                                  {"bits": 4, "group_size": 64})
    return selection.impl.name if selection.impl else "reference"


def test_it_registers_itself_as_qmv4():
    assert REGISTRY.get("qmv4") is Qmv4Linear and Qmv4Linear.ops == ("qmv4",)


def test_without_options_the_declarations_choose(made):
    on, dispatcher = _apply(made, {})

    assert on is True and _choice(dispatcher) == "metal_v1"


def test_two_models_with_their_own_options(made):
    _, first = _apply(made, {"qmv4": {"impl": "metal_v1"}})
    _, second = _apply(made, {"qmv4": {"impl": "reference"}})

    assert (_choice(first), _choice(second)) == ("metal_v1", "reference")


def test_a_missing_implementation_warns_and_runs_the_reference(made, caplog):
    with caplog.at_level(logging.WARNING):
        _, dispatcher = _apply(made, {"qmv4": {"impl": "cuda_v1", "x": 1}})

    assert _choice(dispatcher) == "reference"
    assert "no implementation 'cuda_v1'" in caplog.text
    assert "unknown key 'x'" in caplog.text


def test_it_swaps_every_4_bit_layer_it_has_a_kernel_for():
    model = Model()

    assert Qmv4Linear().swap(model, Dispatcher(Kernel())) == 2
    assert isinstance(model.layers[0].q_proj, ExtQuantizedLinear)
    assert isinstance(model.layers[0].mlp.gate_proj, ExtQuantizedLinear)
    assert Qmv4Linear().swap(Model(), Dispatcher(None)) == 0
