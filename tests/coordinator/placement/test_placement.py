"""``Placement``: pack onto the held GPUs, take a new one only under ``max_gpus``, make room by
unloading the least recently used idle models, offload a bounded share, otherwise wait for a
busy resident to drain — never interrupting it."""

from __future__ import annotations

import asyncio
import dataclasses

import pytest

from omnia_infer.coordinator.metrics import ServingMetrics
from omnia_infer.coordinator.placement.placement import EngineBusy, Placement, Resident
from omnia_infer.core.contracts.admission.refusals import DevicesInUse, EnsureRefused
from omnia_infer.core.telemetry import MetricRegistry
from tests.fakes.agent import FakeAgent
from tests.helpers import fake_probe, gpu

#: On its seats; none is taken here.
AGENT = FakeAgent({})


class FakeReplica:
    def __init__(self, device, *, idle_for=0.0, on_unload=None):
        self.device = device
        self.running = True
        self.offload = 0.0
        self.unloaded_with = None
        self._idle_for = idle_for
        self._on_unload = on_unload

    def idle_seconds(self):
        return self._idle_for

    async def unload(self, reason):
        self.running = False
        self.unloaded_with = reason
        if self._on_unload is not None:
            self._on_unload()


class FakePool:
    def __init__(self, busy=0):
        self.requests = busy
        self.draining = False

    def busy(self):
        return self.requests

    def drain(self):
        self.draining = True

    def undrain(self):
        self.draining = False


class Card:
    """One GPU whose used memory follows what runs on it, as a real probe re-reads it."""

    def __init__(self, index, total=24000, base_used=0):
        self.index, self.total, self.base_used = index, total, base_used
        self.residents: list[Resident] = []

    def device(self):
        used = self.base_used + sum(r.required_mib for r in self.residents if r.replica.running)
        return gpu(self.index, used=used, total=self.total)

    def resident(self, name, mib, *, busy=0, idle_for=0.0):
        replica = FakeReplica(gpu(self.index, total=self.total), idle_for=idle_for)
        resident = Resident(name, replica, mib, FakePool(busy))
        self.residents.append(resident)
        return resident


class CardProbe:
    """A probe over :class:`Card`s, eligible unless a card says otherwise."""

    registry_name = "nvidia"
    user_exclusive = True

    def __init__(self, *cards, foreign=()):
        self.cards = cards
        self.foreign = set(foreign)

    def effective_devices(self):
        return [dataclasses.replace(card.device(), owners_known=True,
                                    foreign_apps=1 if card.index in self.foreign else 0)
                for card in self.cards]

    def eligibility(self, device):
        return device.eligibility(self.user_exclusive)


def _everyone(*cards):
    return lambda: [r for card in cards for r in card.residents]


async def _still_waiting(task):
    """Assert ``task`` (a placement) is waiting, then cancel it and see it end."""
    await asyncio.sleep(0.05)
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def _place(placement, need, residents, **kwargs):
    seat = await placement.place(need, residents, **kwargs)
    seat.release()
    return seat


class TestPacking:
    async def test_two_models_share_one_gpu_while_they_fit(self):
        card = Card(0)
        card.resident("a", 8000)
        seat = await _place(Placement(CardProbe(card, Card(1)), AGENT), 8000, _everyone(card))
        assert seat.device.id == "nvidia:0" and seat.offload == 0.0

    async def test_the_held_gpu_left_fullest_is_chosen(self):
        roomy, snug = Card(0), Card(1)
        roomy.resident("a", 2000)
        snug.resident("b", 14000)
        placement = Placement(CardProbe(roomy, snug), AGENT, max_gpus=2)
        seat = await _place(placement, 8000, _everyone(roomy, snug))
        assert seat.device.id == "nvidia:1"

    async def test_with_nothing_held_a_free_gpu_is_taken(self):
        seat = await _place(Placement(CardProbe(Card(0), Card(1)), AGENT), 8000, lambda: [])
        assert seat.device.id == "nvidia:1"


class TestTheGpuCap:
    async def test_with_one_gpu_a_second_is_never_taken_the_lru_idle_model_goes(self):
        card = Card(0)
        recent = card.resident("recent", 10000, idle_for=5)
        old = card.resident("old", 10000, idle_for=600)
        seat = await _place(Placement(CardProbe(card, Card(1)), AGENT, max_gpus=1), 8000,
                            _everyone(card))
        assert seat.device.id == "nvidia:0"
        assert old.replica.unloaded_with == "making room for another model"
        assert recent.replica.running

    async def test_with_two_gpus_a_second_is_taken_and_nothing_is_unloaded(self):
        card = Card(0)
        a = card.resident("a", 10000)
        b = card.resident("b", 10000)
        seat = await _place(Placement(CardProbe(card, Card(1)), AGENT, max_gpus=2), 8000,
                            _everyone(card))
        assert seat.device.id == "nvidia:1"
        assert a.replica.running and b.replica.running

    async def test_a_busy_model_is_never_unloaded_for_room(self):
        card = Card(0)
        busy = card.resident("busy", 10000, busy=1, idle_for=900)
        idle = card.resident("idle", 10000, idle_for=1)
        await _place(Placement(CardProbe(card), AGENT), 8000, _everyone(card))
        assert busy.replica.running and not idle.replica.running


class TestOffload:
    async def test_an_offloadable_model_keeps_a_bounded_share_in_ram(self):
        card = Card(0, total=10000)
        card.resident("a", 2000, busy=1)
        placement = Placement(CardProbe(card), AGENT, max_offload=0.25,
                              host_ram_free=lambda _d: 64000)
        seat = await _place(placement, 9000, _everyone(card), offloadable=True)
        assert seat.device.id == "nvidia:0"
        assert seat.offload == pytest.approx(0.12)

    async def test_an_engine_that_cannot_offload_waits_instead(self):
        card = Card(0, total=10000)
        resident = card.resident("a", 2000, busy=1)
        placement = Placement(CardProbe(card), AGENT, max_offload=0.25,
                              host_ram_free=lambda _d: 64000)
        task = asyncio.create_task(placement.place(9000, _everyone(card)))
        await asyncio.sleep(0.05)
        assert resident.pool.draining
        await _still_waiting(task)
        assert not resident.pool.draining

    async def test_more_than_max_offload_is_not_offloaded(self):
        card = Card(0, total=10000)
        card.resident("a", 4000, busy=1)
        placement = Placement(CardProbe(card), AGENT, max_offload=0.25,
                              host_ram_free=lambda _d: 64000)
        await _still_waiting(asyncio.create_task(
            placement.place(9000, _everyone(card), offloadable=True)))

    async def test_no_offload_when_the_ram_has_no_room_for_it(self):
        card = Card(0, total=10000)
        card.resident("a", 2000, busy=1)
        placement = Placement(CardProbe(card), AGENT, max_offload=0.25,
                              host_ram_free=lambda _d: 500)
        await _still_waiting(asyncio.create_task(
            placement.place(9000, _everyone(card), offloadable=True)))

    async def test_an_idle_model_is_unloaded_before_anything_is_offloaded(self):
        card = Card(0, total=10000)
        idle = card.resident("a", 2000)
        placement = Placement(CardProbe(card), AGENT, host_ram_free=lambda _d: 64000)
        seat = await _place(placement, 9000, _everyone(card), offloadable=True)
        assert seat.offload == 0.0 and not idle.replica.running


class TestWaiting:
    async def test_over_the_cap_the_load_waits_for_a_busy_model_then_takes_its_place(self):
        card = Card(0)
        busy = card.resident("busy", 20000, busy=1)
        placement = Placement(CardProbe(card, Card(1)), AGENT, max_gpus=1)
        task = asyncio.create_task(_place(placement, 8000, _everyone(card)))
        await asyncio.sleep(0.05)
        assert not task.done() and busy.replica.running and busy.pool.draining
        busy.pool.requests = 0
        placement.notify()
        seat = await asyncio.wait_for(task, 1)
        assert seat.device.id == "nvidia:0" and not busy.replica.running
        assert not busy.pool.draining

    async def test_nothing_of_its_own_to_make_room_is_engine_busy_at_once(self):
        card = Card(0, base_used=20000)
        with pytest.raises(EngineBusy, match="even with every model of its own"):
            await _place(Placement(CardProbe(card), AGENT), 8000, lambda: [])

    async def test_a_model_bigger_than_any_gpu_is_engine_busy(self):
        card = Card(0)
        card.resident("a", 2000, busy=1)
        with pytest.raises(EngineBusy):
            await _place(Placement(CardProbe(card), AGENT), 30000, _everyone(card))


class TestExclusive:
    async def test_a_gpu_another_user_computes_on_is_never_taken(self):
        seat = await _place(Placement(CardProbe(Card(0), Card(1), foreign={1}), AGENT, max_gpus=2),
                            8000, lambda: [])
        assert seat.device.id == "nvidia:0"

    async def test_every_gpu_another_users_is_devices_in_use(self):
        with pytest.raises(DevicesInUse, match="every GPU is in use by another user"):
            await _place(Placement(CardProbe(Card(0), foreign={0}), AGENT), 8000, lambda: [])

    async def test_a_held_gpu_another_user_joined_is_not_made_room_on(self):
        card = Card(0)
        idle = card.resident("idle", 20000)
        placement = Placement(CardProbe(card, Card(1), foreign={0}), AGENT, max_gpus=1)
        with pytest.raises(DevicesInUse, match="nvidia:0 is now in use by another user"):
            await _place(placement, 8000, _everyone(card))
        assert idle.replica.running

    async def test_turned_off_a_shared_gpu_is_used_as_before(self):
        probe = CardProbe(Card(0), foreign={0})
        probe.user_exclusive = False
        seat = await _place(Placement(probe, AGENT), 8000, lambda: [])
        assert seat.device.id == "nvidia:0"


def test_no_room_is_a_refusal_the_gateway_knows():
    assert issubclass(EngineBusy, EnsureRefused)


async def test_a_model_on_the_cpu_only_takes_a_place_at_once():
    probe = fake_probe([gpu(0, used=20000, busy=True)])
    seat = await Placement(probe, AGENT).place(0, lambda: [], computes=False)
    assert seat.device.id == "nvidia:0"


async def test_a_seat_holds_the_turn_until_released():
    placement = Placement(CardProbe(Card(0), Card(1)), AGENT, max_gpus=2)
    first = await placement.place(1000, lambda: [])
    second = asyncio.create_task(placement.place(1000, lambda: []))
    await asyncio.sleep(0.02)
    assert not second.done()
    first.release()
    first.release()  # idempotent
    (await asyncio.wait_for(second, 1)).release()


class TestTheStepItRecords:
    """Each seat is counted once, under the step that found it (a-e, or ``cpu``)."""

    @staticmethod
    def _placement(probe, **kwargs):
        metrics = ServingMetrics(MetricRegistry())
        return Placement(probe, AGENT, metrics=metrics, probe_name="nvidia", **kwargs), metrics

    @staticmethod
    def _steps(metrics) -> list[tuple[str, float]]:
        return [(labels["step"], value) for labels, value in metrics.placements.samples()]

    async def test_a_best_fit_on_a_held_gpu(self):
        card = Card(0)
        card.resident("a", 8000)
        placement, metrics = self._placement(CardProbe(card, Card(1)))
        await _place(placement, 8000, _everyone(card))
        assert self._steps(metrics) == [("best_fit", 1)]

    async def test_b_a_new_gpu(self):
        placement, metrics = self._placement(CardProbe(Card(0)))
        await _place(placement, 8000, lambda: [])
        assert self._steps(metrics) == [("new_gpu", 1)]

    async def test_c_after_unloading_an_idle_model(self):
        card = Card(0)
        card.resident("old", 20000, idle_for=600)
        placement, metrics = self._placement(CardProbe(card, Card(1)), max_gpus=1)
        await _place(placement, 8000, _everyone(card))
        assert self._steps(metrics) == [("after_unload", 1)]

    async def test_d_an_offload(self):
        card = Card(0, total=10000)
        card.resident("a", 2000, busy=1)
        placement, metrics = self._placement(CardProbe(card), host_ram_free=lambda _d: 64000)
        await _place(placement, 9000, _everyone(card), offloadable=True)
        assert self._steps(metrics) == [("offload", 1)]

    async def test_e_after_draining_a_busy_model(self):
        card = Card(0)
        busy = card.resident("busy", 20000, busy=1)
        placement, metrics = self._placement(CardProbe(card, Card(1)), max_gpus=1)
        task = asyncio.create_task(_place(placement, 8000, _everyone(card)))
        await asyncio.sleep(0.05)
        assert self._steps(metrics) == []
        busy.pool.requests = 0
        placement.notify()
        await asyncio.wait_for(task, 1)
        assert self._steps(metrics) == [("after_drain", 1)]
        [(_name, _labels, waits)] = [s for s in metrics.placement_wait.series()
                                     if s[0].endswith("_count")]
        assert waits == 1

    async def test_a_model_on_the_cpu(self):
        placement, metrics = self._placement(fake_probe([gpu(0)]))
        await placement.place(0, lambda: [], computes=False)
        assert self._steps(metrics) == [("cpu", 1)]

    async def test_a_refusal_counts_nothing(self):
        placement, metrics = self._placement(CardProbe(Card(0, base_used=20000)))
        with pytest.raises(EngineBusy):
            await _place(placement, 8000, lambda: [])
        assert self._steps(metrics) == []


class TestASpareReplica:
    """``place_spare``: one more replica of a running model takes only a fresh, free GPU under
    ``max_gpus``; it never unloads, drains or offloads anything."""

    @staticmethod
    async def _spare(placement, need, residents):
        seat = await placement.place_spare(need, residents)
        seat.release()
        return seat

    async def test_it_takes_a_fresh_free_card_counted_as_scale_out(self):
        card = Card(0)
        card.resident("m", 10000)
        metrics = ServingMetrics(MetricRegistry())
        placement = Placement(CardProbe(card, Card(1)), AGENT, max_gpus=2, metrics=metrics,
                              probe_name="nvidia")
        seat = await self._spare(placement, 10000, _everyone(card))
        assert seat.device.id == "nvidia:1" and seat.offload == 0.0
        assert [(labels["step"], value) for labels, value in metrics.placements.samples()] == [
            ("scale_out", 1)]

    async def test_its_own_replicas_card_already_making_max_gpus_is_engine_busy(self):
        card = Card(0)
        card.resident("m", 10000)
        with pytest.raises(EngineBusy, match="already holds 1 of the 1"):
            await self._spare(Placement(CardProbe(card, Card(1)), AGENT, max_gpus=1), 10000,
                              _everyone(card))

    async def test_it_never_unloads_an_idle_resident_nor_drains_a_busy_one(self):
        own, other = Card(0), Card(1)
        own.resident("m", 10000)
        idle = other.resident("idle", 20000, idle_for=600)
        busy = other.resident("busy", 2000, busy=1)
        placement = Placement(CardProbe(own, other), AGENT, max_gpus=3)
        with pytest.raises(EngineBusy, match="no free GPU"):
            await self._spare(placement, 10000, _everyone(own, other))
        assert idle.replica.running and busy.replica.running and not busy.pool.draining

    async def test_it_skips_a_card_another_user_computes_on(self):
        card = Card(0)
        card.resident("m", 10000)
        placement = Placement(CardProbe(card, Card(1), Card(2), foreign={2}), AGENT, max_gpus=3)
        seat = await self._spare(placement, 10000, _everyone(card))
        assert seat.device.id == "nvidia:1"

    async def test_every_card_another_users_is_devices_in_use(self):
        with pytest.raises(DevicesInUse):
            await self._spare(Placement(CardProbe(Card(0), Card(1), foreign={0, 1}), AGENT,
                                        max_gpus=2), 10000, lambda: [])

    async def test_a_refusal_gives_the_turn_back(self):
        card = Card(0)
        card.resident("m", 10000)
        placement = Placement(CardProbe(card), AGENT, max_gpus=1)
        with pytest.raises(EngineBusy):
            await self._spare(placement, 10000, _everyone(card))
        (await asyncio.wait_for(placement.place(1000, _everyone(card)), 1)).release()


class Mac(Card):
    """A Mac's one device (D47): its used memory is the machine's own (the OS, Anki, CPU-mode
    replicas: ``base_used``) plus what runs on its GPU."""

    def device(self):
        from omnia_infer.core.devices import Device

        used = self.base_used + sum(r.required_mib for r in self.residents if r.replica.running)
        return Device(backend="apple", index=0, name="Apple M4", memory_total_mib=self.total,
                      memory_used_mib=used, exclusive=True)

    def resident(self, name, mib, *, busy=0, idle_for=0.0):
        resident = super().resident(name, mib, busy=busy, idle_for=idle_for)
        resident.replica.device = self.device()
        return resident


class MacProbe(CardProbe):
    registry_name = "apple"

    def effective_devices(self):
        return [card.device() for card in self.cards]


class TestMacMemoryInUse:
    """D47: a load on a Mac's GPU sees what the machine really holds, not 16 GB of room."""

    async def test_an_idle_model_is_unloaded_when_the_machine_s_own_use_leaves_too_little(self):
        mac = Mac(0, total=16384, base_used=10000)
        text = mac.resident("text", 4800, idle_for=60.0)

        seat = await _place(Placement(MacProbe(mac), AGENT), 2200, _everyone(mac))

        assert seat.device.id == "apple:0"
        assert text.replica.unloaded_with == "making room for another model"

    async def test_it_fits_beside_a_resident_when_the_machine_has_room(self):
        mac = Mac(0, total=16384, base_used=5000)
        text = mac.resident("text", 4800, idle_for=60.0)

        await _place(Placement(MacProbe(mac), AGENT), 2200, _everyone(mac))

        assert text.replica.running

    async def test_a_busy_model_is_waited_for_never_interrupted(self):
        mac = Mac(0, total=16384, base_used=10000)
        text = mac.resident("text", 4800, busy=1)

        task = asyncio.create_task(Placement(MacProbe(mac), AGENT).place(2200, _everyone(mac)))

        await asyncio.sleep(0.05)
        assert text.pool.draining and text.replica.running
        await _still_waiting(task)

    async def test_a_model_bigger_than_what_the_machine_can_free_is_refused(self):
        mac = Mac(0, total=16384, base_used=14000)
        mac.resident("speech", 600, idle_for=5.0)

        with pytest.raises(EngineBusy):
            await Placement(MacProbe(mac), AGENT).place(4800, _everyone(mac))
