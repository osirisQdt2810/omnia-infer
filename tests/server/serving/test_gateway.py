"""Swapping what the gateway serves: drained, in place, and never half done."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.config import (
    AppConfig,
    ConfigError,
    DevicesConfig,
    ManagedConfig,
    ModelChoice,
    ModelSpec,
    PathsConfig,
    ServerConfig,
)
from omnia_infer.devices import DeviceError
from omnia_infer.server.serving.gateway import DrainTimeout, Gateway
from tests.helpers import fake_probe, gpu, until

TEXT = ModelSpec("omnia-local", "text", "vllm", 8722, options={"model": "t"})
OTHER = ModelSpec("other", "text", "llamacpp", 8724, options={"model": "o.gguf"})


def _config(tmp_path, *models, probe="nvidia", managed=None):
    return AppConfig(ServerConfig(), PathsConfig(state=tmp_path / "state"),
                     DevicesConfig(probe=probe), tuple(models), managed=managed)


def _probes(**by_name):
    """A probe factory answering ``by_name[name]``, or DeviceError for a name it lacks."""
    def factory(name):
        if name not in by_name:
            raise DeviceError(f"device probe {name!r} is configured but not available here")
        return by_name[name]
    return factory


@pytest.fixture
def gateway(tmp_path):
    gateway = Gateway(_config(tmp_path, TEXT), fake_probe([gpu(7)]),
                      probe_factory=_probes(nvidia=fake_probe([gpu(7)]),
                                            cpu=fake_probe([gpu(0, backend="cpu")], "cpu")))
    gateway.poll_seconds = 0.01
    return gateway


def _record_stops(manager):
    stopped = []

    async def shutdown(reason="gateway shutting down"):
        stopped.append(manager)

    manager.shutdown = shutdown
    return stopped


async def test_a_swap_waits_for_the_requests_in_flight_then_stops_the_old_models(gateway,
                                                                                  tmp_path):
    old = gateway.manager
    stopped = _record_stops(old)
    release = asyncio.Event()

    async def request():
        async with gateway.using() as manager:
            await release.wait()
            return manager

    in_flight = asyncio.create_task(request())
    await until(lambda: gateway.in_flight == 1)
    swap = asyncio.create_task(gateway.reconfigure(_config(tmp_path, OTHER, probe="cpu")))
    await asyncio.sleep(0.05)
    assert not swap.done() and stopped == []
    release.set()
    assert await in_flight is old
    await swap
    assert stopped == [old]
    assert list(gateway.manager.engines) == ["other"] and gateway.mode == "cpu"
    await gateway.shutdown()


async def test_a_request_during_a_swap_waits_and_reaches_the_new_models(gateway, tmp_path):
    _record_stops(gateway.manager)
    release = asyncio.Event()

    async def first():
        async with gateway.using():
            await release.wait()

    async def second():
        async with gateway.using() as manager:
            return list(manager.engines)

    holding = asyncio.create_task(first())
    await until(lambda: gateway.in_flight == 1)
    swap = asyncio.create_task(gateway.reconfigure(_config(tmp_path, OTHER)))
    await asyncio.sleep(0.02)
    late = asyncio.create_task(second())
    await asyncio.sleep(0.05)
    assert not late.done()
    release.set()
    await holding
    await swap
    assert await late == ["other"]
    await gateway.shutdown()


async def test_a_drain_that_runs_out_changes_nothing(gateway, tmp_path):
    gateway.drain_timeout_seconds = 0.05
    old = gateway.manager
    stopped = _record_stops(old)
    release = asyncio.Event()

    async def request():
        async with gateway.using():
            await release.wait()

    holding = asyncio.create_task(request())
    await until(lambda: gateway.in_flight == 1)
    with pytest.raises(DrainTimeout, match="still in flight"):
        await gateway.reconfigure(_config(tmp_path, OTHER))
    assert gateway.manager is old and stopped == []
    release.set()
    await holding


async def test_a_config_that_cannot_be_served_changes_nothing(gateway, tmp_path):
    old = gateway.manager
    bad = ModelSpec("bad", "text", "mlx", 8725, options={"model": "m"})  # Apple-only engine
    with pytest.raises(ConfigError):
        await gateway.reconfigure(_config(tmp_path, bad))
    assert gateway.manager is old


class TestAGpuThatCannotBeProbed:
    def test_a_managed_home_is_served_on_the_cpu_and_says_why(self, tmp_path):
        config = _config(tmp_path, probe="nvidia", managed=ManagedConfig.of_mode("gpu"))
        gateway = Gateway(config, probe_factory=_probes(
            cpu=fake_probe([gpu(0, backend="cpu")], "cpu")))
        assert gateway.mode == "cpu"
        assert gateway.mode_error["mode"] == "gpu"
        assert gateway.mode_error["reason_code"] == "probe_failed"
        assert "not available here" in gateway.mode_error["reason"]

    def test_a_hand_config_still_fails_at_startup(self, tmp_path):
        with pytest.raises(DeviceError):
            Gateway(_config(tmp_path, TEXT, probe="nvidia"), probe_factory=_probes())

    async def test_switching_back_to_the_cpu_clears_the_error(self, tmp_path):
        cpu = fake_probe([gpu(0, backend="cpu")], "cpu")
        gateway = Gateway(_config(tmp_path, probe="nvidia", managed=ManagedConfig.of_mode("gpu")),
                          probe_factory=_probes(cpu=cpu))
        await gateway.reconfigure(_config(tmp_path, probe="cpu",
                                          managed=ManagedConfig.of_mode("cpu")))
        assert gateway.mode_error is None and gateway.mode == "cpu"
        await gateway.shutdown()


#: A speech model chosen in CPU mode beside a GPU text model (0.5).
CPU_SPEECH = ModelSpec("whisper", "stt", "faster_whisper", 8725, options={"model": "w"},
                       probe="cpu")


class TestAModelOnItsOwnProbe:
    def test_it_is_placed_by_the_probe_it_names(self, tmp_path):
        nvidia, cpu = fake_probe([gpu(7)]), fake_probe([gpu(0, backend="cpu")], "cpu")
        gateway = Gateway(_config(tmp_path, OTHER, CPU_SPEECH),
                          probe_factory=_probes(nvidia=nvidia, cpu=cpu))
        engines = gateway.manager.engines
        assert (engines["other"].probe, engines["whisper"].probe) == (nvidia, cpu)
        assert gateway.mode == "gpu" and gateway.manager.on_gpu() == {"other": True,
                                                                       "whisper": False}

    def test_with_the_gpu_gone_every_model_runs_on_the_one_cpu_probe(self, tmp_path):
        cpu = fake_probe([gpu(0, backend="cpu")], "cpu")
        managed = ManagedConfig(ModelChoice("other", "gpu"), (ModelChoice("whisper", "cpu"),))
        gateway = Gateway(_config(tmp_path, OTHER, CPU_SPEECH, managed=managed),
                          probe_factory=_probes(cpu=cpu))
        assert gateway.mode_error["mode"] == "gpu"
        assert {engine.probe for engine in gateway.manager.engines.values()} == {cpu}
