"""``Dispatcher``: priority, constraint rejections with reasons, the cache, the order of
authority, and a build failure falling back to the reference."""

from __future__ import annotations

import logging
from types import MappingProxyType

import pytest
from omnia_kernels.core.dispatch import DeviceInfo, Dispatcher, Selection
from omnia_kernels.core.impl import KernelImpl
from omnia_kernels.core.registry import ImplDecl, KernelConfigError, OpDecl, OpRegistry

M4 = DeviceInfo("metal", "apple-m4")


def _impl(name, backend="metal", priority=10, archs=("apple-m1+",), **constraints):
    return ImplDecl(op="toy", name=name, backend=backend, archs=archs,
                    dtypes=("float16", "float32"), constraints=MappingProxyType(constraints),
                    priority=priority, entry=f"impls.{backend}.impl:Toy")


def _registry(*impls):
    op = OpDecl("toy", "", ("m", "n"), ("bits",), ("float16", "float32"), impls)
    return OpRegistry({"toy": op})


class TestDeviceInfo:
    @pytest.mark.parametrize("pattern, arch, admitted", [
        ("apple-m1+", "apple-m4", True), ("apple-m4+", "apple-m4", True),
        ("apple-m5+", "apple-m4", False), ("apple-m4", "apple-m4", True),
        ("any", "whatever", True), ("sm80+", "apple-m4", False),
    ])
    def test_matches(self, pattern, arch, admitted):
        assert DeviceInfo("metal", arch).matches(pattern) is admitted


class TestSelection:
    def test_the_highest_priority_that_holds_wins(self):
        dispatcher = Dispatcher(_registry(_impl("slow", priority=1), _impl("fast", priority=9)),
                                M4)

        selection = dispatcher.select("toy", "float16", (1, 64), {"bits": 4})

        assert selection.impl.name == "fast"
        assert selection.rejected == (("slow", "lower priority than fast"),)

    def test_each_rejection_says_why(self):
        registry = _registry(_impl("cuda", backend="cuda"), _impl("m5", archs=("apple-m5+",)),
                             _impl("eight", bits=8), _impl("wide", n={"multiple_of": 128}),
                             _impl("cpu", backend="cpu", archs=("any",)))

        selection = Dispatcher(registry, M4).select("toy", "float16", (1, 64),
                                                                {"bits": 4})

        assert selection.impl is None
        assert dict(selection.rejected) == {
            "cuda": "backend cuda, the device is metal",
            "m5": "architecture apple-m4 is not in apple-m5+",
            "eight": "bits=4 breaks 8",
            "wide": "n=64 breaks {'multiple_of': 128}",
            "cpu": "backend cpu, the device is metal"}
        assert selection.describe().startswith("reference (rejected ")

    def test_a_dtype_outside_the_declaration_is_rejected(self):
        selection = Dispatcher(_registry(_impl("a")), M4).select(
            "toy", "bfloat16", (1, 64))

        assert selection.rejected == (("a", "dtype bfloat16 is not in float16, float32"),)

    def test_a_missing_parameter_is_a_rejection(self):
        selection = Dispatcher(_registry(_impl("a", bits=4)), M4).select(
            "toy", "float16", (1, 64))

        assert selection.rejected == (("a", "bits is not given"),)

    @pytest.mark.parametrize("rule, value, holds", [
        ([32, 64], 64, True), ([32, 64], 16, False), ({"min": 8, "max": 16}, 17, False),
        ({"min": 8}, 8, True), ({"multiple_of": 8}, 24, True)])
    def test_lists_and_ranges(self, rule, value, holds):
        selection = Dispatcher(_registry(_impl("a", n=rule)), M4).select(
            "toy", "float16", (1, value))

        assert (selection.impl is not None) is holds

    def test_the_wrong_number_of_dims_is_an_error(self):
        with pytest.raises(KernelConfigError, match="selected on"):
            Dispatcher(_registry(_impl("a")), M4).select("toy", "float16", (1,))

    def test_selections_are_cached_and_logged_once(self, caplog):
        dispatcher = Dispatcher(_registry(_impl("a")), M4)

        with caplog.at_level(logging.INFO, logger="omnia_kernels.dispatch"):
            first = dispatcher.select("toy", "float16", (1, 64))
            second = dispatcher.select("toy", "float16", (1, 64))

        assert first is second
        assert len(caplog.records) == 1 and "toy float16 (1, 64)" in caplog.records[0].message


class TestAuthority:
    def test_the_model_s_choice_beats_the_declarations(self):
        registry = _registry(_impl("a", priority=9), _impl("b", priority=1))

        selection = Dispatcher(registry, M4, override={"toy": "b"}).select(
            "toy", "float16", (1, 64))

        assert selection.impl.name == "b"
        assert selection.rejected == (("a", "the model chose b"),)

    def test_reference_forces_the_stock_path(self):
        dispatcher = Dispatcher(_registry(_impl("a")), M4, override={"toy": "reference"})

        assert dispatcher.select("toy", "float16", (1, 64)).impl is None

    def test_a_choice_nobody_declares_warns_and_runs_the_reference(self, caplog):
        with caplog.at_level(logging.WARNING, logger="omnia_kernels.dispatch"):
            dispatcher = Dispatcher(_registry(_impl("a")), M4, override={"toy": "cuda_v9"})

        assert dispatcher.select("toy", "float16", (1, 64)).impl is None
        assert "no implementation 'cuda_v9'" in caplog.text

    def test_an_unknown_op_is_an_error_at_start(self):
        with pytest.raises(KernelConfigError, match="unknown op"):
            Dispatcher(_registry(_impl("a")), M4, override={"nope": "a"})

    def test_the_environment_has_no_say(self, monkeypatch):
        monkeypatch.setenv("OMNIA_KERNELS_TOY", "reference")
        registry = _registry(_impl("a"))

        assert Dispatcher(registry, M4).select("toy", "float16", (1, 64)).impl.name == "a"


class _Kernel(KernelImpl):
    warmed: list = []

    def warmup(self, dtype, shape, params):
        self.warmed.append(shape)

    def __call__(self, *args, **kwargs):
        return "ran"


class _Broken(KernelImpl):
    def warmup(self, dtype, shape, params):
        raise RuntimeError("Unable to build metal library")

    def __call__(self, *args, **kwargs):
        return None


class TestKernels:
    def test_the_chosen_kernel_is_built_once_and_warmed_per_shape(self, monkeypatch):
        impl = _impl("a")
        monkeypatch.setattr(ImplDecl, "load", lambda self: _Kernel)
        dispatcher = Dispatcher(_registry(impl), M4)
        _Kernel.warmed = []

        one = dispatcher.kernel("toy", "float16", (1, 64))
        two = dispatcher.kernel("toy", "float16", (1, 128))
        again = dispatcher.kernel("toy", "float16", (1, 64))

        assert one is two is again and one() == "ran"
        assert _Kernel.warmed == [(1, 64), (1, 128)]

    def test_the_reference_has_no_kernel(self):
        dispatcher = Dispatcher(_registry(_impl("a", backend="cpu")), M4)

        assert dispatcher.kernel("toy", "float16", (1, 64)) is None

    def test_a_build_failure_rejects_the_implementation_and_falls_back(self, monkeypatch,
                                                                        caplog):
        monkeypatch.setattr(ImplDecl, "load", lambda self: _Broken)
        dispatcher = Dispatcher(_registry(_impl("a")), M4)

        with caplog.at_level(logging.WARNING, logger="omnia_kernels.dispatch"):
            kernel = dispatcher.kernel("toy", "float16", (1, 64))

        selection = dispatcher.select("toy", "float16", (1, 64))
        assert kernel is None and selection.impl is None
        assert selection.rejected[0] == ("a", "failed to build: RuntimeError: Unable to build "
                                              "metal library")
        assert "Unable to build" in caplog.text


def test_a_selection_without_rejections_describes_only_its_choice():
    assert Selection(_impl("a")).describe() == "a"
