"""``ModelManager`` over an agent it is given (``agent_factory``, phase 2): the factory gets what
lists every pool's workers and its agent is the one coordinated; ``revive`` starts again every
pool's ended replicas; with no factory it builds ``LocalAgent`` as before (L12)."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.inference.agents import LocalAgent
from omnia_infer.inference.serving import ModelManager
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from tests.fakes.agent import FakeAgent
from tests.helpers import FakeWorkers, fake_probe, gpu, until


def _pool(tmp_path, model_id, mib=1000):
    return WorkerPool(model_id, mib, tmp_path, launch_factory=lambda port, device, offload: None)


def test_the_factory_gets_the_workers_and_its_agent_is_used(tmp_path):
    given = []

    def factory(workers):
        given.append(workers)
        return FakeAgent({"nvidia": [gpu(0)]})

    manager = ModelManager({"nvidia": fake_probe([gpu(7)])}, agent_factory=factory)
    pool = _pool(tmp_path, "a")
    manager.register(ModelRef("a", Mode.GPU), "text", pool, "nvidia", "vllm")
    [workers] = given
    assert isinstance(manager.agent, FakeAgent)
    assert list(workers()) == pool.workers
    assert [d.device.id for d in manager._placements["nvidia"].devices.agent.inventory(
        "nvidia").devices] == ["nvidia:0"]


def test_without_a_factory_it_builds_the_local_agent():
    manager = ModelManager({"nvidia": fake_probe([gpu(0)])})
    assert isinstance(manager.agent, LocalAgent)


async def test_revive_starts_every_pools_ended_replicas_again(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    probe = fake_probe([gpu(0), gpu(1)])
    manager = ModelManager({}, max_gpus=2, agent_factory=lambda workers: LocalAgent(
        {"nvidia": probe}, workers=workers, agent_id="given"))
    pools = {name: _pool(tmp_path, name) for name in ("a", "b", "c")}
    for name, pool in pools.items():
        manager.register(ModelRef(name, Mode.GPU), "text", pool, "nvidia", "vllm")
    for name in ("a", "b"):
        await manager.forward(ModelRef(name, Mode.GPU), "POST", "/x", b"", {})
    assert manager.agent.agent_id == "given" and manager.revive() == 0
    for name in ("a", "b"):
        pools[name].workers[0]._group.code = -1  # their agent was lost
    assert manager.revive() == 2
    await until(lambda: all(pools[n].running() for n in ("a", "b")))
    assert sorted(fakes.models_launched()) == ["a", "a", "b", "b"]
    assert not pools["c"].running(), "a pool with nothing ended is left alone"
