"""``ModelManager`` over an agent it is given (``agent_factory``, phase 2): the factory gets what
lists every pool's replicas and its agent is the one coordinated; ``revive`` starts again every
pool's ended replicas; ``local_manager`` hands it a ``LocalAgent``, as ``serve`` does."""

from __future__ import annotations

from omnia_infer.agent.local.in_process import LocalAgent
from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.model_manager import ModelManager
from omnia_infer.coordinator.replicas.pool import ReplicaPool
from tests.fakes.agent import FakeAgent
from tests.fakes.asking import to_model
from tests.fakes.managers import local_manager
from tests.helpers import FakeRuns, fake_probe, gpu, until


def _pool(tmp_path, model_id, mib=1000):
    return ReplicaPool(model_id, mib, launch_factory=lambda port, device, offload: None)


def test_the_factory_gets_the_workers_and_its_agent_is_used(tmp_path):
    given = []

    def factory(replicas):
        given.append(replicas)
        return FakeAgent({"nvidia": [gpu(0)]})

    manager = ModelManager({"nvidia": fake_probe([gpu(7)])}, agent_factory=factory)
    pool = _pool(tmp_path, "a")
    manager.register(ModelRef("a", Mode.GPU), "text", pool, "nvidia", "vllm")
    [replicas] = given
    assert isinstance(manager.agent, FakeAgent)
    assert list(replicas()) == pool.replicas
    assert [d.device.id for d in manager._placements["nvidia"].devices.agent.inventory(
        "nvidia").devices] == ["nvidia:0"]


def test_without_a_factory_it_builds_the_local_agent():
    manager = local_manager({"nvidia": fake_probe([gpu(0)])})
    assert isinstance(manager.agent, LocalAgent)


async def test_revive_starts_every_pools_ended_replicas_again(tmp_path, monkeypatch):
    fakes = FakeRuns(monkeypatch)
    probe = fake_probe([gpu(0), gpu(1)])
    manager = ModelManager({}, max_gpus=2, agent_factory=lambda replicas: LocalAgent(
        {"nvidia": probe}, fakes.host, processes=replicas, agent_id="given"))
    pools = {name: _pool(tmp_path, name) for name in ("a", "b", "c")}
    for name, pool in pools.items():
        manager.register(ModelRef(name, Mode.GPU), "text", pool, "nvidia", "vllm")
    for name in ("a", "b"):
        await to_model(manager, ModelRef(name, Mode.GPU), "POST", "/x", b"", {})
    assert manager.agent.agent_id == "given" and manager.revive() == 0
    for name in ("a", "b"):
        pools[name].replicas[0]._run.code = -1  # their agent was lost
    assert manager.revive() == 2
    await until(lambda: all(pools[n].running() for n in ("a", "b")))
    assert sorted(fakes.models_launched()) == ["a", "a", "b", "b"]
    assert not pools["c"].running(), "a pool with nothing ended is left alone"


async def test_a_draining_agents_devices_reach_every_pool_on_the_watch(tmp_path, monkeypatch):
    """1.0: each look hands every pool the devices its agent names as draining, with a spare
    seat that unloads nothing (whatever ``max_replicas``); one process never watches."""
    local = local_manager({"nvidia": fake_probe([gpu(0)])})
    local.start_retiring()
    assert local._retiring is None and local.retire() == 0
    agent = FakeAgent({"nvidia": [gpu(0), gpu(1)]})
    agent.draining = lambda: frozenset({"nvidia:0"})
    manager = ModelManager({}, agent_factory=lambda _workers: agent)
    monkeypatch.setattr(ModelManager, "retire_seconds", 0.01)
    pool = _pool(tmp_path, "a")
    manager.register(ModelRef("a", Mode.GPU), "text", pool, "nvidia", "vllm")
    seen = []
    monkeypatch.setattr(pool, "retire", lambda devices, spare: seen.append((devices, spare)) or 1)
    manager.start_retiring()
    await until(lambda: len(seen) >= 2)
    devices, spare = seen[0]
    assert devices == frozenset({"nvidia:0"}) and spare is not None
    await manager.shutdown()
    assert manager._retiring is None
