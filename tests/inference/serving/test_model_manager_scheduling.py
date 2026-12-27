"""``ModelManager`` sharing one GPU between models, end to end through real pools and placement
(no process starts): a load that finds the GPU full of busy models waits for one to finish,
drains it, takes its place; loads wait first come, first served; nothing in flight is cut."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.inference.engines.launch import WorkerLaunch
from omnia_infer.inference.serving.model_manager import ModelManager
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.inference.serving.replicas.request_queue import LoadTimeout
from tests.helpers import FakeWorkers, fake_probe, gpu, until

SIZES = {"a": 12000, "b": 12000, "z": 8000}


def _ref(model_id: str) -> ModelRef:
    return ModelRef(model_id, Mode.GPU)


class Gpu:
    """One 24 GB card whose used memory is what the manager runs on it."""

    def __init__(self, tmp_path, sizes, load_wait_seconds=5.0):
        probe = fake_probe([])
        probe.list_devices = lambda: [gpu(0, used=self._used(), total=24000)]
        self.manager = ModelManager({"nvidia": probe}, max_gpus=1,
                                    load_wait_seconds=load_wait_seconds, exclusive=True)
        self.pools = {}
        for model_id, mib in sizes.items():
            pool = WorkerPool(model_id, mib, tmp_path,
                              launch_factory=lambda port, device, offload: None)
            self.manager.register(_ref(model_id), "text", pool, "nvidia", "llamacpp")
            self.pools[model_id] = pool

    def _used(self) -> int:
        return sum(pool.on_device_mib(w) for pool in self.pools.values()
                   for w in pool.workers if w.running)

    def ask(self, model_id: str) -> asyncio.Task:
        return asyncio.create_task(self.manager.forward(_ref(model_id), "POST",
                                                        "/v1/chat/completions", b"{}", {}))


async def test_third_model_waits_for_busy_residents_then_loads(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    card = Gpu(tmp_path, SIZES)
    fakes.hold(fakes.reply, "a")
    fakes.hold(fakes.reply, "b")
    a, b = card.ask("a"), card.ask("b")
    await until(lambda: card.pools["a"].in_flight() and card.pools["b"].in_flight())

    z = card.ask("z")
    await asyncio.sleep(0.05)
    assert not z.done() and fakes.models_launched() == ["a", "b"]

    fakes.reply["a"].set()
    assert (await a)[0] == "a on nvidia:0"
    assert (await asyncio.wait_for(z, 2))[0] == "z on nvidia:0"
    assert fakes.unloaded == ["a"]
    assert card.manager.loaded_modes("b") == ("gpu",)
    fakes.reply["b"].set()
    assert (await b)[0] == "b on nvidia:0"


async def test_draining_resident_takes_no_new_requests_while_a_load_waits(tmp_path,
                                                                          monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    card = Gpu(tmp_path, {"a": 20000, "z": 8000})
    fakes.hold(fakes.reply, "a")
    first = card.ask("a")
    await until(lambda: card.pools["a"].in_flight())
    z = card.ask("z")
    await until(lambda: card.pools["a"].draining)

    second = card.ask("a")
    await asyncio.sleep(0.05)
    assert card.pools["a"].in_flight() == 1 and card.pools["a"].busy() == 1
    assert not second.done()

    fakes.reply["a"].set()
    assert (await first)[0] == "a on nvidia:0"
    assert (await asyncio.wait_for(z, 2))[0] == "z on nvidia:0"
    # The held request then goes through placement like any cold one: z makes way for it.
    assert (await asyncio.wait_for(second, 2))[0] == "a on nvidia:0"
    assert fakes.models_launched() == ["a", "z", "a"]
    assert fakes.unloaded == ["a", "z"]


async def test_waiting_loads_are_fifo(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    card = Gpu(tmp_path, {"a": 20000, "z1": 20000, "z2": 20000})
    fakes.hold(fakes.reply, "a")
    a = card.ask("a")
    await until(lambda: card.pools["a"].in_flight())
    z1 = card.ask("z1")
    await asyncio.sleep(0.02)
    z2 = card.ask("z2")
    await asyncio.sleep(0.02)

    fakes.reply["a"].set()
    await asyncio.wait_for(asyncio.gather(a, z1, z2), 2)
    assert fakes.models_launched() == ["a", "z1", "z2"]


async def test_inflight_request_never_interrupted(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    card = Gpu(tmp_path, {"a": 20000, "z": 8000}, load_wait_seconds=0.2)
    fakes.hold(fakes.reply, "a")
    a = card.ask("a")
    await until(lambda: card.pools["a"].in_flight())

    with pytest.raises(LoadTimeout):
        await card.ask("z")
    await until(lambda: not card.pools["z"].workers[0].starting)

    assert fakes.unloaded == [] and not card.pools["a"].draining
    fakes.reply["a"].set()
    assert (await a)[0] == "a on nvidia:0"


async def test_with_two_gpus_allowed_the_third_model_takes_the_second_at_once(tmp_path,
                                                                              monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    probe = fake_probe([gpu(0), gpu(1)])
    manager = ModelManager({"nvidia": probe}, max_gpus=2, exclusive=True)
    for model_id in ("a", "z"):
        pool = WorkerPool(model_id, 20000, tmp_path,
                          launch_factory=lambda port, device, offload: None)
        manager.register(_ref(model_id), "text", pool, "nvidia", "llamacpp")
    await manager.forward(_ref("a"), "POST", "/x", b"{}", {})
    probe.devices = [gpu(0), gpu(1, used=20000)]  # what "a" now holds, as the probe reads it
    await manager.forward(_ref("z"), "POST", "/x", b"{}", {})
    assert fakes.launched == [("a", "nvidia:1", 0.0), ("z", "nvidia:0", 0.0)]


class TrueCard:
    """One 24000 MiB card whose used memory is what each model REALLY holds once up, whatever
    its pool declares: vLLM preallocates 21600 (0.9 of the card), and holds 500 while it starts.
    So placement can only see vLLM's real share through its launch's ``device_mib``."""

    HOLDS = {"vllm": 21600, "llama": 14000}

    def __init__(self, tmp_path, fakes, *, llama_mib=14000):
        self.fakes = fakes
        probe = fake_probe([])
        probe.list_devices = lambda: [gpu(0, used=self._used(), total=24000)]
        self.manager = ModelManager({"nvidia": probe}, max_gpus=1, load_wait_seconds=5.0,
                                    exclusive=True)
        self.pools = {
            "vllm": WorkerPool("vllm", 10000, tmp_path, launch_factory=lambda port, device,
                               offload: WorkerLaunch(argv=("vllm",), device_mib=21600)),
            "llama": WorkerPool("llama", llama_mib, tmp_path,
                                launch_factory=lambda port, device, offload: None),
        }
        for model_id, pool in self.pools.items():
            engine = "vllm" if model_id == "vllm" else "llamacpp"
            self.manager.register(_ref(model_id), "text", pool, "nvidia", engine)

    def _used(self) -> int:
        used = 0
        for model_id, pool in self.pools.items():
            for worker in pool.workers:
                if worker.running:
                    up = self.fakes.ready[model_id].is_set()
                    used += self.HOLDS[model_id] if up or model_id != "vllm" else 500
        return used

    def ask(self, model_id: str) -> asyncio.Task:
        return asyncio.create_task(self.manager.forward(_ref(model_id), "POST",
                                                        "/v1/chat/completions", b"{}", {}))


async def test_idle_vllm_is_unloaded_for_a_llamacpp_model_instead_of_engine_busy(tmp_path,
                                                                                 monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    card = TrueCard(tmp_path, fakes)
    assert (await card.ask("vllm"))[0] == "vllm on nvidia:0"

    assert (await asyncio.wait_for(card.ask("llama"), 2))[0] == "llama on nvidia:0"
    assert fakes.unloaded == ["vllm"]


async def test_busy_vllm_is_drained_then_unloaded(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    card = TrueCard(tmp_path, fakes)
    fakes.hold(fakes.reply, "vllm")
    vllm = card.ask("vllm")
    await until(lambda: card.pools["vllm"].in_flight())

    llama = card.ask("llama")
    await until(lambda: card.pools["vllm"].draining)
    assert not llama.done() and fakes.models_launched() == ["vllm"]

    fakes.reply["vllm"].set()
    assert (await vllm)[0] == "vllm on nvidia:0"
    assert (await asyncio.wait_for(llama, 2))[0] == "llama on nvidia:0"
    assert fakes.unloaded == ["vllm"]


async def test_nothing_packs_beside_a_starting_vllm(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    card = TrueCard(tmp_path, fakes, llama_mib=6000)
    fakes.hold(fakes.ready, "vllm")
    vllm = card.ask("vllm")
    await until(lambda: card.pools["vllm"].workers and card.pools["vllm"].workers[0].running)

    llama = card.ask("llama")
    await asyncio.sleep(0.05)
    assert fakes.models_launched() == ["vllm"] and not llama.done()

    fakes.ready["vllm"].set()
    assert (await vllm)[0] == "vllm on nvidia:0"
    assert (await asyncio.wait_for(llama, 2))[0] == "llama on nvidia:0"
    assert fakes.models_launched() == ["vllm", "llama"]


class TwoCards:
    """Two 24000 MiB cards whose used memory is what the manager runs on each; one model
    allowed two replicas, full at one request each."""

    def __init__(self, tmp_path, *, max_gpus):
        probe = fake_probe([])
        probe.list_devices = lambda: [gpu(i, used=self._used(f"nvidia:{i}"), total=24000)
                                      for i in (0, 1)]
        self.manager = ModelManager({"nvidia": probe}, max_gpus=max_gpus, load_wait_seconds=5.0,
                                    exclusive=True)
        self.pool = WorkerPool("m", 10000, tmp_path, max_concurrency=1, max_replicas=2,
                               launch_factory=lambda port, device, offload: None)
        self.pool.scale_out_after_seconds = 0.05
        self.manager.register(_ref("m"), "text", self.pool, "nvidia", "vllm")

    def _used(self, device_id: str) -> int:
        return 10 + sum(self.pool.on_device_mib(w) for w in self.pool.workers
                        if w.running and w.device is not None and w.device.id == device_id)

    def ask(self) -> asyncio.Task:
        return asyncio.create_task(self.manager.forward(_ref("m"), "POST", "/x", b"{}", {}))

    async def saturate(self) -> list[asyncio.Task]:
        """Full for longer than the window: the third request asks for a spare."""
        asked = [self.ask()]
        await until(lambda: self.pool.in_flight() == 1)
        asked.append(self.ask())
        await until(lambda: self.pool.waiting() == 1)
        await asyncio.sleep(0.08)
        asked.append(self.ask())
        await until(lambda: len(self.pool.workers) == 2)
        return asked


async def test_second_replica_lands_on_the_second_gpu(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    cards = TwoCards(tmp_path, max_gpus=2)
    fakes.hold(fakes.reply, "m")
    asked = await cards.saturate()
    await until(lambda: cards.pool.workers[1].running and not cards.pool.workers[1].starting)
    assert [device for _m, device, _o in fakes.launched] == ["nvidia:1", "nvidia:0"]
    fakes.reply["m"].set()
    await asyncio.gather(*asked)
    assert fakes.unloaded == []


async def test_no_second_replica_with_max_gpus_one(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    cards = TwoCards(tmp_path, max_gpus=1)
    fakes.hold(fakes.reply, "m")
    asked = await cards.saturate()
    await until(lambda: not cards.pool.workers[1].starting)
    fakes.reply["m"].set()
    assert all(r == "m on nvidia:1" for r, _w in await asyncio.gather(*asked))
    assert len(fakes.launched) == 1 and not cards.pool.workers[1].running
