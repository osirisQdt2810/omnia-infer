"""``VllmCustomOp``: an optimisation registers its replacement as vLLM's out-of-tree custom op
only when each of its ops has a CUDA or HIP implementation."""

from __future__ import annotations

from types import MappingProxyType

import pytest
from omnia_ext_vllm.runtime.custom_op import VllmCustomOp
from omnia_kernels.core.dispatch import DeviceInfo
from omnia_kernels.core.extension import EngineContext
from omnia_kernels.core.registry import ImplDecl, OpDecl, OpRegistry


class Fused:
    pass


class FusedPlug(VllmCustomOp):
    id = "fused"
    ops = ("fused",)
    vllm_name = "SiluAndMul"

    def replacement(self) -> type:
        return Fused


def ctx(backend: str) -> EngineContext:
    impl = ImplDecl(op="fused", name="v1", backend=backend, archs=("any",), dtypes=("float16",),
                    constraints=MappingProxyType({}), priority=1, entry="impls.x:Y")
    registry = OpRegistry({"fused": OpDecl("fused", "", ("n",), (), ("float16",), (impl,))})
    return EngineContext("vllm", registry, DeviceInfo("cuda"))


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_a_gpu_implementation_registers_the_replacement(fake_vllm, backend):
    assert FusedPlug().apply(ctx(backend), {}) is True
    assert fake_vllm == [(Fused, "SiluAndMul")]


def test_without_one_vllm_s_own_op_stays(fake_vllm):
    assert FusedPlug().apply(ctx("metal"), {}) is False
    assert fake_vllm == []
