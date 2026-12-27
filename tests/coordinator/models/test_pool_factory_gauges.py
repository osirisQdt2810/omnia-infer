"""``ReplicaPoolFactory`` stamps each launch with its engine's ``gauges``: where the node agent
reads that replica's load, unless the launch names gauges of its own, which it keeps. The launch
is otherwise the engine's own."""

from __future__ import annotations

import dataclasses

from omnia_infer.client.schemas.values import Mode
from omnia_infer.coordinator.models.pool_factory import ReplicaPoolFactory
from omnia_infer.core.contracts.engine.gauges import EngineGauges
from omnia_infer.core.devices.base import Device
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.home import HomeLayout
from omnia_infer.core.home.tables.models.hand_written import ModelSpec as HandModelSpec
from omnia_infer.engines.text.backends.llamacpp.engine import LlamaCppEngine
from omnia_infer.engines.text.backends.vllm.engine import VllmEngine
from omnia_infer.library.catalog import ModelCatalog
from omnia_infer.library.catalog.offer import BackendResolver, ModelOffer
from omnia_infer.library.install.state.engines import InstallRecord

CUDA = Device(backend="cuda", index=0, name="cuda", memory_total_mib=24000)


def _factory(tmp_path, accelerator: str) -> ReplicaPoolFactory:
    env = Environment(Platform("linux", "x86_64", accelerator), MemoryModel("discrete", 32768))
    return ReplicaPoolFactory(HomeLayout(tmp_path), InstallRecord(tmp_path / "installed.json"),
                             env)


def _catalog_launch(tmp_path, spec_id: str, mode: Mode, accelerator: str, device: Device):
    factory = _factory(tmp_path, accelerator)
    spec = ModelCatalog().get(spec_id)
    variant = ModelOffer(BackendResolver()).resolve(spec, mode, factory.environment)
    return factory.build(spec, mode, variant).pool._launch_factory(9000, device)


def test_a_vllm_catalog_launch_carries_vllms_gauges(tmp_path):
    launch = _catalog_launch(tmp_path, "qwen2.5-14b-instruct", Mode.GPU, "cuda", CUDA)
    assert launch.gauges == VllmEngine.gauges
    assert launch.argv[1:4] == ("-m", "vllm.entrypoints.cli.main", "serve")


def test_a_llamacpp_catalog_launch_carries_its_slots(tmp_path):
    cpu = Device(backend="cpu", index=0, name="cpu", memory_total_mib=24000)
    launch = _catalog_launch(tmp_path, "qwen3-1.7b-q4_k_m", Mode.CPU, "cpu", cpu)
    assert launch.gauges == LlamaCppEngine.gauges


def test_a_hand_launch_carries_its_engines_gauges(tmp_path):
    hand = HandModelSpec(id="m", kind="text", engine="vllm", required_mib=1000,
                         options={"model": "repo/m"})
    launch = _factory(tmp_path, "cuda").build_hand(hand).pool._launch_factory(9000, CUDA)
    assert launch.gauges == VllmEngine.gauges


def test_a_launch_that_names_its_own_gauges_keeps_them(tmp_path, monkeypatch):
    own = EngineGauges.prometheus(running=("own_running",), waiting=(), kv_usage=(),
                                  path="/own")
    launch = VllmEngine.launch

    def launch_with_own_gauges(self, *args):
        return dataclasses.replace(launch(self, *args), gauges=own)

    monkeypatch.setattr(VllmEngine, "launch", launch_with_own_gauges)
    built = _catalog_launch(tmp_path, "qwen2.5-14b-instruct", Mode.GPU, "cuda", CUDA)
    assert built.gauges == own
