"""``Placement``: prefer a held device; on ``single_device``, stop the idle resident in the way."""

from __future__ import annotations

import dataclasses

import pytest

from omnia_infer.devices import DevicesInUse
from omnia_infer.inference.serving.scheduling.placement import EngineBusy, Placement, Resident
from tests.helpers import fake_probe, gpu


class FakeWorker:
    def __init__(self, device=None, running=True):
        self.device = device
        self.running = running
        self.unloaded_with = None

    async def unload(self, reason):
        self.running = False
        self.unloaded_with = reason


async def test_without_single_device_each_model_gets_its_own_device():
    probe = fake_probe([gpu(0, used=0), gpu(1, used=0)])
    placement = Placement(probe, single_device=False)
    device = await placement.place(1000, [])
    assert device.index in (0, 1)


async def test_single_device_reuses_the_held_device_when_it_fits():
    probe = fake_probe([gpu(0, used=1000, total=24000)])
    placement = Placement(probe, single_device=True)
    held = FakeWorker(device=gpu(0, used=1000, total=24000))
    residents = [Resident("other", held, required_mib=1000, in_flight=lambda: 0)]
    device = await placement.place(500, residents)
    assert device.index == 0


async def test_single_device_stops_an_idle_resident_to_make_room():
    """Freed memory only shows up once the probe is asked again — a real probe re-reads the
    device after the evicted process is gone; this fake mimics that by updating what it
    reports the moment ``unload`` runs, the same signal a real ``nvidia-smi`` read would give."""
    state = {"used": 23000}

    class ShrinkingProbe:
        registry_name = "nvidia"

        def list_devices(self):
            return [gpu(0, used=state["used"], total=24000)]

        def pick(self, required_mib, prefer=(), *, single_device=False, computes=True):
            device = self.list_devices()[0]
            return device if device.has_room(required_mib) else None

        def eligibility(self, device):
            return device.eligibility(True)

    placement = Placement(ShrinkingProbe(), single_device=True)
    held = FakeWorker(device=gpu(0, used=23000, total=24000))

    async def unload(reason):
        held.running = False
        held.unloaded_with = reason
        state["used"] = 0

    held.unload = unload
    residents = [Resident("other", held, required_mib=23000, in_flight=lambda: 0)]
    device = await placement.place(2000, residents, make_room=True)
    assert device.index == 0
    assert held.unloaded_with == "making room for another model"


async def test_single_device_refuses_without_make_room_when_it_does_not_fit():
    probe = fake_probe([gpu(0, used=23000, total=24000)])
    placement = Placement(probe, single_device=True)
    held = FakeWorker(device=gpu(0, used=23000, total=24000))
    residents = [Resident("other", held, required_mib=23000, in_flight=lambda: 0)]
    with pytest.raises(EngineBusy, match="does not fit"):
        await placement.place(2000, residents, make_room=False)


class TestSingleDeviceOnACardAnotherUserJoined:
    """``single_device`` with a resident already running on the card: ``[devices] exclusive``
    is checked on that held card itself (the probe's ``pick`` is not asked then)."""

    @staticmethod
    def _held(own_apps=0, foreign_apps=0):
        card = dataclasses.replace(gpu(0, used=1000, total=24000), owners_known=True,
                                   own_apps=own_apps, foreign_apps=foreign_apps)
        worker = FakeWorker(device=card)
        return fake_probe([card]), worker, [Resident("other", worker, 1000, lambda: 0)]

    async def test_a_card_holding_only_our_own_processes_still_places(self):
        probe, _worker, residents = self._held(own_apps=1)
        device = await Placement(probe, single_device=True).place(500, residents)
        assert device.id == "nvidia:0"

    async def test_a_card_another_user_joined_is_refused_and_nothing_is_drained(self):
        probe, worker, residents = self._held(own_apps=1, foreign_apps=1)
        with pytest.raises(DevicesInUse, match="nvidia:0 is now in use by another user"):
            await Placement(probe, single_device=True).place(500, residents, make_room=True)
        assert worker.running and worker.unloaded_with is None

    async def test_a_model_that_only_takes_a_place_is_not_refused(self):
        probe, _worker, residents = self._held(foreign_apps=1)
        device = await Placement(probe, single_device=True).place(0, residents, computes=False)
        assert device.id == "nvidia:0"

    async def test_turned_off_the_shared_card_places_as_before(self):
        probe, _worker, residents = self._held(foreign_apps=1)
        probe.user_exclusive = False
        assert (await Placement(probe, single_device=True).place(500, residents)).id == "nvidia:0"
