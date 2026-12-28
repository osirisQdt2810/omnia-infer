"""``Placement`` across machines: ``accepts`` narrows the devices of a load, a spare and a CPU
model alike; ``max_gpus`` counts the GPUs held on every node together; when every held GPU is
one this model may not take, an idle one gives its place up, a busy one makes it busy (not
another user's); and an offload is bounded by the RAM
of its seat's own machine."""

from __future__ import annotations

import asyncio
import dataclasses

import pytest

from omnia_infer.coordinator.placement.placement import EngineBusy, Placement
from tests.coordinator.placement.test_placement import (
    AGENT,
    Card,
    CardProbe,
    _everyone,
    _place,
    _still_waiting,
)


class NodeCard(Card):
    """A :class:`Card` on node ``node``."""

    def __init__(self, node, index, **kwargs):
        super().__init__(index, **kwargs)
        self.node = node

    def device(self):
        return dataclasses.replace(super().device(), node=self.node)

    def resident(self, name, mib, **kwargs):
        resident = super().resident(name, mib, **kwargs)
        resident.replica.device = dataclasses.replace(resident.replica.device, node=self.node)
        return resident


def _on(*nodes):
    return lambda device: device.node in nodes


async def test_a_load_takes_only_an_accepted_device():
    a, b = NodeCard("gpu-a", 0), NodeCard("gpu-b", 0)
    placement = Placement(CardProbe(a, b), AGENT, max_gpus=2)
    seat = await _place(placement, 8000, lambda: [], accepts=_on("gpu-a"))
    assert seat.device.id == "gpu-a/nvidia:0"
    seat = await _place(placement, 8000, lambda: [], accepts=_on("gpu-b"))
    assert seat.device.id == "gpu-b/nvidia:0"


async def test_a_spare_takes_only_an_accepted_device():
    a0, a1, b0 = NodeCard("gpu-a", 0), NodeCard("gpu-a", 1), NodeCard("gpu-b", 0)
    a0.resident("m", 8000, busy=1)
    placement = Placement(CardProbe(a0, a1, b0), AGENT, max_gpus=3)
    seat = await placement.place_spare(8000, _everyone(a0), accepts=_on("gpu-b"))
    seat.release()
    assert seat.device.id == "gpu-b/nvidia:0"
    with pytest.raises(EngineBusy):
        await placement.place_spare(8000, _everyone(a0), accepts=_on("gpu-c"))


async def test_a_cpu_model_takes_only_an_accepted_device():
    a, b = NodeCard("gpu-a", 0), NodeCard("gpu-b", 0)
    seat = await Placement(CardProbe(a, b), AGENT).place(0, lambda: [], computes=False,
                                                  accepts=_on("gpu-b"))
    assert seat.device.node == "gpu-b"
    with pytest.raises(EngineBusy):
        await Placement(CardProbe(a, b), AGENT).place(0, lambda: [], computes=False,
                                               accepts=_on("gpu-c"))


async def test_max_gpus_is_a_total_across_nodes():
    a0, a1 = NodeCard("gpu-a", 0), NodeCard("gpu-a", 1)
    b0, b1 = NodeCard("gpu-b", 0), NodeCard("gpu-b", 1)
    a0.resident("x", 20000, busy=1)
    b0.resident("y", 20000, busy=1)
    placement = Placement(CardProbe(a0, a1, b0, b1), AGENT, max_gpus=2)
    await _still_waiting(asyncio.create_task(placement.place(8000, _everyone(a0, b0))))


async def test_held_gpus_this_model_cannot_take_make_it_busy_not_foreign():
    a0, b0 = NodeCard("gpu-a", 0), NodeCard("gpu-b", 0)
    a0.resident("x", 20000, busy=1)
    placement = Placement(CardProbe(a0, b0), AGENT, max_gpus=1)
    with pytest.raises(EngineBusy, match="none of them can run this model"):
        await placement.place(8000, _everyone(a0), accepts=_on("gpu-b"))


async def test_an_idle_model_on_a_gpu_this_model_cannot_take_gives_its_place_up():
    a0, b0 = NodeCard("gpu-a", 0), NodeCard("gpu-b", 0)
    x = a0.resident("x", 20000, idle_for=60)
    placement = Placement(CardProbe(a0, b0), AGENT, max_gpus=1)
    seat = await _place(placement, 8000, _everyone(a0), accepts=_on("gpu-b"))
    assert seat.device.id == "gpu-b/nvidia:0"
    assert x.replica.unloaded_with == "making room for another model"


async def test_an_offload_is_bounded_by_its_seats_own_ram():
    a, b = NodeCard("gpu-a", 0, total=10000), NodeCard("gpu-b", 0, total=10000)
    a.resident("x", 2000, busy=1)
    b.resident("y", 2000, busy=1)
    ram = {"gpu-a": 500, "gpu-b": 64000}
    asked = []

    def free(device):
        asked.append(device.node)
        return ram[device.node]

    placement = Placement(CardProbe(a, b), AGENT, max_gpus=2, max_offload=0.25, host_ram_free=free)
    seat = await _place(placement, 9000, _everyone(a, b), offloadable=True)
    assert seat.device.id == "gpu-b/nvidia:0" and seat.offload == pytest.approx(0.12)
    assert set(asked) == {"gpu-a", "gpu-b"}


async def test_nothing_is_given_up_for_a_gpu_that_could_not_take_the_model_anyway():
    a0, b0 = NodeCard("gpu-a", 0), NodeCard("gpu-b", 0, total=4000)
    x = a0.resident("x", 20000, idle_for=60)
    placement = Placement(CardProbe(a0, b0), AGENT, max_gpus=1)
    with pytest.raises(EngineBusy):
        await placement.place(8000, _everyone(a0), accepts=_on("gpu-b"))
    assert x.replica.running


async def test_every_door_on_the_gpu_given_up_closes_before_the_first_unload():
    a0, b0 = NodeCard("gpu-a", 0), NodeCard("gpu-b", 0)
    x = a0.resident("x", 10000, idle_for=60)
    y = a0.resident("y", 10000, idle_for=50)
    seen = []
    x.replica._on_unload = lambda: seen.append((x.pool.draining, y.pool.draining))
    placement = Placement(CardProbe(a0, b0), AGENT, max_gpus=1)
    seat = await _place(placement, 8000, _everyone(a0), accepts=_on("gpu-b"))
    assert seat.device.node == "gpu-b" and seen == [(True, True)]
    assert not x.pool.draining and not y.pool.draining
