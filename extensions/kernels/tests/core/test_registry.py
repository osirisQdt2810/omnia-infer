"""``OpRegistry``: every ``op.toml`` read strictly; an unknown name is an error."""

from __future__ import annotations

import dataclasses
import textwrap
from pathlib import Path

import pytest
from omnia_kernels.core.registry import KernelConfigError, OpRegistry

GOOD = """
[op]
name = "toy"
summary = "a toy"
dims = ["m", "n"]
params = ["bits"]
dtypes = ["float16", "float32"]

[[impl]]
name = "metal_v1"
backend = "metal"
archs = ["apple-m1+"]
dtypes = ["float16"]
priority = 100
entry = "impls.metal.impl:Toy"

[impl.constraints]
bits = 4
m = 1
n = { multiple_of = 8, min = 8 }

[[impl]]
name = "cpu_ref"
backend = "cpu"
archs = ["any"]
dtypes = ["float16", "float32"]
priority = 1
experimental = true
entry = "impls.cpu.impl:Toy"
"""


def _ops(tmp_path: Path, text: str, folder: str = "toy") -> Path:
    (tmp_path / folder).mkdir()
    (tmp_path / folder / "op.toml").write_text(textwrap.dedent(text), encoding="utf-8")
    return tmp_path


class TestLoading:
    def test_reads_an_op_and_its_implementations(self, tmp_path):
        registry = OpRegistry.load(_ops(tmp_path, GOOD))

        op = registry.op("toy")
        metal, cpu = registry.impls("toy")
        assert (op.dims, op.params, op.dtypes) == (("m", "n"), ("bits",), ("float16", "float32"))
        assert (metal.backend, metal.archs, metal.priority) == ("metal", ("apple-m1+",), 100)
        assert dict(metal.constraints) == {"bits": 4, "m": 1, "n": {"multiple_of": 8, "min": 8}}
        assert cpu.experimental and not metal.experimental
        assert registry.names() == ("toy",)

    def test_the_shipped_ops_load(self):
        assert "qmv4" in OpRegistry.default().names()

    def test_an_implementation_loads_its_class(self):
        impl = OpRegistry.default().impl("qmv4", "cpu_ref")

        assert impl.load().__name__ == "CpuQmv4"

    def test_every_implementation_is_its_op_s_kind_of_kernel(self):
        from omnia_kernels.core.impl import KernelImpl
        from omnia_kernels.ops.qmv4.impls.base import Qmv4Impl

        classes = [impl.load() for impl in OpRegistry.default().impls("qmv4")]

        assert all(issubclass(cls, Qmv4Impl) and issubclass(cls, KernelImpl) for cls in classes)

    def test_an_entry_that_is_no_kernel_impl_is_refused(self):
        impl = dataclasses.replace(OpRegistry.default().impl("qmv4", "cpu_ref"),
                                   entry="reference:QmvReference")

        with pytest.raises(KernelConfigError, match="is not a KernelImpl"):
            impl.load()


class TestStrictness:
    @pytest.mark.parametrize("change, message", [
        (("summary = \"a toy\"", "summary = \"a toy\"\ncolour = \"red\""), "unknown key"),
        (("backend = \"metal\"", "backend = \"opencl\""), "backend 'opencl'"),
        (("dtypes = [\"float16\"]", "dtypes = [\"int3\"]"), "unknown dtype"),
        (("bits = 4", "bits = 4\nwidth = 3"), "names no dim or parameter"),
        (("m = 1", "m = true"), "not true or false"),
        (("m = 1", "m = { most = 3 }"), "is an int, a list of ints"),
        (("m = 1", "m = { multiple_of = 0 }"), "multiple_of is above 0"),
        (("priority = 100", "priority = \"high\""), "priority is an integer"),
        (("entry = \"impls.metal.impl:Toy\"", "entry = \"impls.metal.impl\""), "entry is"),
        (("experimental = true", "experimental = 1"), "experimental is true or false"),
        (("dims = [\"m\", \"n\"]", "dims = []"), "dims is a list of strings"),
        (("dtypes = [\"float16\", \"float32\"]\n", "dtypes = [\"float32\"]\n"),
         "declares a dtype the op does not"),
        (("params = [\"bits\"]", "params = [\"n\"]"), "name each thing once"),
        (("n = { multiple_of = 8, min = 8 }", "n = { min = 9, max = 8 }"), "min is above max"),
    ])
    def test_a_schema_break_names_itself(self, tmp_path, change, message):
        with pytest.raises(KernelConfigError, match=message):
            OpRegistry.load(_ops(tmp_path, GOOD.replace(*change, 1)))

    def test_a_duplicate_implementation_is_refused(self, tmp_path):
        text = GOOD.replace('name = "cpu_ref"', 'name = "metal_v1"')

        with pytest.raises(KernelConfigError, match="declared twice"):
            OpRegistry.load(_ops(tmp_path, text))

    def test_an_op_named_unlike_its_folder_is_refused(self, tmp_path):
        with pytest.raises(KernelConfigError, match="its folder 'other'"):
            OpRegistry.load(_ops(tmp_path, GOOD, folder="other"))

    def test_an_unknown_table_is_refused(self, tmp_path):
        with pytest.raises(KernelConfigError, match="unknown table"):
            OpRegistry.load(_ops(tmp_path, GOOD + "\n[extra]\na = 1\n"))

    def test_toml_that_does_not_parse_names_its_file(self, tmp_path):
        with pytest.raises(KernelConfigError, match="op.toml"):
            OpRegistry.load(_ops(tmp_path, "[op\n"))

    def test_unknown_names_are_errors(self, tmp_path):
        registry = OpRegistry.load(_ops(tmp_path, GOOD))

        with pytest.raises(KernelConfigError, match="unknown op 'nope'"):
            registry.op("nope")
        with pytest.raises(KernelConfigError, match="no implementation 'cuda_v9'"):
            registry.impl("toy", "cuda_v9")
