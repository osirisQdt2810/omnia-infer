"""``OotRegistrar`` and the ``vllm.general_plugins`` entry point: every registered optimisation
is applied on a supported vLLM on Linux CUDA, nothing elsewhere; none is registered in 1.1."""

from __future__ import annotations

import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - 3.10 only
    import tomli as tomllib

import omnia_ext_vllm
from omnia_ext_vllm.runtime.registrar import OotRegistrar
from omnia_ext_vllm.runtime.registry import discovered
from omnia_ext_vllm.system.checks import SystemChecks
from omnia_kernels.core.extension_registry import ExtensionRegistry
from test_vllm_custom_op import Fused, FusedPlug, ctx

ROOT = Path(__file__).resolve().parents[4]


class _Checks:
    def __init__(self, why_not: str) -> None:
        self.why_not = why_not

    def run(self) -> str:
        return self.why_not


def _plugs() -> ExtensionRegistry:
    registry = ExtensionRegistry("vllm")
    registry.register(FusedPlug)
    return registry


def test_the_entry_point_is_declared():
    project = tomllib.loads((ROOT / "extensions/vllm/pyproject.toml").read_text())

    assert project["project"]["entry-points"]["vllm.general_plugins"] == {
        "omnia": "omnia_ext_vllm:register"}
    assert callable(omnia_ext_vllm.register)


def test_a_supported_cuda_vllm_applies_each_optimisation(fake_vllm):
    registered = OotRegistrar(ctx("cuda").registry, _Checks(""), _plugs()).register()

    assert registered == ("SiluAndMul",) and fake_vllm == [(Fused, "SiluAndMul")]


def test_an_op_without_a_gpu_implementation_is_not_registered(fake_vllm):
    assert OotRegistrar(ctx("metal").registry, _Checks(""), _plugs()).register() == ()
    assert fake_vllm == []


def test_failed_checks_register_nothing(fake_vllm):
    assert OotRegistrar(ctx("cuda").registry, _Checks("not Linux (darwin)"),
                        _plugs()).register() == ()
    assert fake_vllm == []


def test_in_1_1_nothing_is_registered(fake_vllm):
    assert discovered().ids() == ()
    assert OotRegistrar(checks=_Checks("")).register() == ()


def test_the_entry_point_is_a_no_op_outside_linux_cuda(monkeypatch, fake_vllm):
    monkeypatch.setattr(SystemChecks, "run", lambda self: "not Linux (darwin)")

    assert omnia_ext_vllm.register() is None
    assert fake_vllm == []
