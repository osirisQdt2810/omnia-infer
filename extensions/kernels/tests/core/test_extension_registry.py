"""``ExtensionRegistry`` (D41): optimisations register themselves and are discovered by
importing their subpackages; a model's ``extensions`` and ``additional_config`` resolve to the
ones it runs: an op's own binding by default, the ids it names otherwise, one optimisation for
many models and several for one; unknown ids are warned about, and an op with no plug point is
an error at start."""

from __future__ import annotations

import logging
import sys
import textwrap

import pytest
from omnia_kernels.core.extension import Extension
from omnia_kernels.core.extension_registry import ExtensionRegistry
from omnia_kernels.core.registry import KernelConfigError


def _registry() -> ExtensionRegistry:
    registry = ExtensionRegistry("toy")

    @registry.register
    class Qmv(Extension):
        id = "qmv4"
        ops = ("qmv4",)

        def apply(self, ctx, additional_config):
            return True

    @registry.register
    class Qwen3Mlp(Extension):
        id = "qwen3.qmv4_mlp"
        ops = ("qmv4",)

        def apply(self, ctx, additional_config):
            return True

    @registry.register
    class Fused(Extension):
        id = "qwen3.fused"
        ops = ("qmv4", "silu")

        def apply(self, ctx, additional_config):
            return True

    return registry


def _ids(found) -> list[str]:
    return [extension.id for extension in found]


class TestResolve:
    def test_an_op_alone_runs_its_own_binding(self):
        assert _ids(_registry().resolve(("qmv4",), {})) == ["qmv4"]

    def test_a_named_family_wiring_replaces_the_op_s_default(self):
        found = _registry().resolve(("qmv4",), {"qwen3.qmv4_mlp": {"impl": "metal_v1"}})

        assert _ids(found) == ["qwen3.qmv4_mlp"]

    def test_two_models_share_one_optimisation(self):
        registry = _registry()

        first = registry.resolve(("qmv4",), {"qwen3.qmv4_mlp": {}})
        second = registry.resolve(("qmv4",), {"qwen3.qmv4_mlp": {"impl": "reference"}})

        assert _ids(first) == _ids(second) == ["qwen3.qmv4_mlp"]
        assert first[0] is not second[0], "each model gets its own instance"

    def test_one_model_combines_several(self):
        found = _registry().resolve(("qmv4", "silu"), {"qwen3.fused": {}, "qmv4": {}})

        assert _ids(found) == ["qwen3.fused", "qmv4"]

    def test_an_id_needing_an_op_the_model_does_not_list_is_ignored(self, caplog):
        with caplog.at_level(logging.WARNING, logger="omnia_kernels.extension"):
            found = _registry().resolve(("qmv4",), {"qwen3.fused": {}})

        assert _ids(found) == ["qmv4"]
        assert "'qwen3.fused' runs silu, which the model's extensions do not list" in caplog.text

    def test_an_unknown_id_is_ignored(self, caplog):
        with caplog.at_level(logging.WARNING, logger="omnia_kernels.extension"):
            found = _registry().resolve(("qmv4",), {"llama.thing": {}})

        assert _ids(found) == ["qmv4"]
        assert "'llama.thing' is no optimisation this model can run" in caplog.text

    def test_an_op_with_no_plug_point_is_an_error(self):
        with pytest.raises(KernelConfigError, match="no plug point for fused_moe"):
            _registry().resolve(("fused_moe",), {})


class TestRegistration:
    def test_an_id_is_taken_once(self):
        registry = _registry()

        class Other(Extension):
            id = "qmv4"
            ops = ("qmv4",)

            def apply(self, ctx, additional_config):
                return True

        with pytest.raises(KernelConfigError, match="'qmv4' is taken"):
            registry.register(Other)

    def test_an_optimisation_names_its_id_and_ops(self):
        class Nameless(Extension):
            def apply(self, ctx, additional_config):
                return True

        with pytest.raises(KernelConfigError, match="names its id and its ops"):
            ExtensionRegistry("toy").register(Nameless)

    def test_subpackages_register_themselves_when_discovered(self, tmp_path, monkeypatch):
        root = tmp_path / "toyext"
        (root / "ops" / "qmv4").mkdir(parents=True)
        (root / "__init__.py").write_text(textwrap.dedent("""
            from omnia_kernels.core.extension_registry import ExtensionRegistry
            REGISTRY = ExtensionRegistry("toy")
        """))
        (root / "ops" / "__init__.py").write_text("")
        (root / "ops" / "qmv4" / "__init__.py").write_text(textwrap.dedent("""
            from omnia_kernels.core.extension import Extension
            from toyext import REGISTRY

            @REGISTRY.register
            class Binding(Extension):
                id = "qmv4"
                ops = ("qmv4",)

                def apply(self, ctx, additional_config):
                    return True
        """))
        monkeypatch.syspath_prepend(str(tmp_path))
        try:
            import toyext

            toyext.REGISTRY.discover("toyext.ops")

            assert toyext.REGISTRY.ids() == ("qmv4",)
        finally:
            for name in [n for n in sys.modules if n.startswith("toyext")]:
                del sys.modules[name]
