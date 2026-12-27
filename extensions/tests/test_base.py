"""``Optimisation`` and ``AdditionalConfig`` (D41): a model's own ``additional_config`` drives an
optimisation's choice; one optimisation serves several models, each with its options; unknown
keys are warned about and ignored, and a missing implementation falls back to the reference."""

from __future__ import annotations

import logging
from types import MappingProxyType

from omnia_ext.base import AdditionalConfig, EngineContext, Optimisation
from omnia_ext.kernels.dispatch import DeviceInfo, Dispatcher
from omnia_ext.kernels.registry import ImplDecl, OpDecl, OpRegistry

M4 = DeviceInfo("metal", "apple-m4")


def _impl(name, priority):
    return ImplDecl(op="toy", name=name, backend="metal", archs=("any",), dtypes=("float16",),
                    constraints=MappingProxyType({}), priority=priority,
                    entry="metal.kernel:Toy")


REGISTRY = OpRegistry({"toy": OpDecl("toy", "", ("m", "n"), (), ("float16",),
                                     (_impl("fast", 9), _impl("safe", 1)))})


class ToyOptimisation(Optimisation):
    """Applies by recording the implementation its model's options select."""

    id = "toy"
    ops = ("toy",)
    option_keys = frozenset({"impl", "tile"})

    def __init__(self) -> None:
        self.chosen = None
        self.tile = None

    def apply(self, ctx, additional_config):
        dispatcher = Dispatcher(ctx.registry, ctx.device, override=self.override(additional_config))
        selection = dispatcher.select("toy", "float16", (1, 64))
        self.chosen = selection.impl.name if selection.impl else "reference"
        self.tile = self.options(additional_config).get("tile")
        return selection.impl is not None


CTX = EngineContext("mlx", REGISTRY, M4)


class TestPerModelOptions:
    def test_the_model_s_config_drives_the_selection(self):
        default, chosen = ToyOptimisation(), ToyOptimisation()

        default.apply(CTX, {})
        chosen.apply(CTX, {"toy": {"impl": "safe", "tile": 32}})

        assert (default.chosen, chosen.chosen, chosen.tile) == ("fast", "safe", 32)

    def test_two_models_share_one_optimisation_each_with_its_options(self):
        models = {"model-a": {"toy": {"impl": "fast"}},
                  "model-b": {"toy": {"impl": "reference"}, "other": {"x": 1}}}

        applied = {}
        for model, config in models.items():
            optimisation = ToyOptimisation()
            optimisation.apply(CTX, AdditionalConfig.checked(config, ("toy", "other")))
            applied[model] = optimisation.chosen

        assert applied == {"model-a": "fast", "model-b": "reference"}

    def test_it_reads_only_its_own_table(self):
        config = {"toy": {"tile": 8}, "other": {"impl": "safe"}}

        assert ToyOptimisation().options(config) == {"tile": 8}
        assert ToyOptimisation().override(config) == {}


class TestValidation:
    def test_an_unknown_key_in_its_table_warns_and_is_ignored(self, caplog):
        with caplog.at_level(logging.WARNING, logger="omnia_ext.kernels.extension"):
            options = ToyOptimisation().options({"toy": {"impl": "safe", "colour": "red"}})

        assert options == {"impl": "safe"}
        assert "additional_config.toy: unknown key 'colour'" in caplog.text

    def test_a_table_for_no_optimisation_of_the_model_warns_and_is_dropped(self, caplog):
        with caplog.at_level(logging.WARNING, logger="omnia_ext.kernels.extension"):
            kept = AdditionalConfig.checked({"toy": {"impl": "safe"}, "fused": {"a": 1},
                                             "bad": 3}, ("toy", "bad"))

        assert kept == {"toy": {"impl": "safe"}}
        assert "'fused' is no optimisation this model can run" in caplog.text
        assert "'bad' is 3, not a table" in caplog.text

    def test_a_missing_implementation_warns_and_runs_the_reference(self, caplog):
        optimisation = ToyOptimisation()

        with caplog.at_level(logging.WARNING):
            on = optimisation.apply(CTX, {"toy": {"impl": "cuda_v9"}})

        assert (on, optimisation.chosen) == (False, "reference")
        assert "no implementation 'cuda_v9'" in caplog.text

    def test_an_impl_that_is_not_a_name_is_ignored(self, caplog):
        with caplog.at_level(logging.WARNING, logger="omnia_ext.kernels.extension"):
            assert ToyOptimisation().override({"toy": {"impl": 3}}) == {}
        assert "not a name" in caplog.text

    def test_a_table_that_is_not_a_table_is_ignored(self):
        assert ToyOptimisation().options({"toy": "fast"}) == {}
