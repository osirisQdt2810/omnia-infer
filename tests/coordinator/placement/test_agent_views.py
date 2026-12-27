"""Placement over a ``NodeAgent``: a slice's devices from one inventory read, a resident's
replica from its report (unloaded through the agent), a pool's drain in a fixed order with the
agent's mark, and a seat that orders its load through the agent."""

from __future__ import annotations

import dataclasses

from omnia_infer.coordinator.placement import (
    Placement,
    PoolDrain,
    ReplicaView,
    Resident,
    Seat,
    SliceView,
)
from omnia_infer.core.contracts.agent.messages import LoadOrder, ReplicaReport, ReplicaState
from omnia_infer.core.devices import Eligibility
from tests.fakes.agent import FakeAgent
from tests.helpers import gpu

FOREIGN = dataclasses.replace(gpu(1), owners_known=True, foreign_apps=1)


def _report(replica_id="a#1", device=None, idle=0.0):
    return ReplicaReport(replica_id, replica_id.split("#")[0], ReplicaState.READY,
                         device=device or gpu(0), idle_seconds=idle)


class TestSliceView:
    def test_one_inventory_read_per_look_and_eligibility_from_that_read(self):
        agent = FakeAgent({"nvidia": [gpu(0), FOREIGN]})
        view = SliceView(agent, "nvidia")
        devices = view.effective_devices()
        assert [d.id for d in devices] == ["nvidia:0", "nvidia:1"] and agent.inventory_reads == 1
        assert [view.eligibility(d).eligible for d in devices] == [True, False]
        assert agent.inventory_reads == 1

    def test_eligibility_stays_with_the_last_read(self):
        agent = FakeAgent({"nvidia": [gpu(1)]})
        view = SliceView(agent, "nvidia")
        view.effective_devices()
        agent.devices["nvidia"] = [FOREIGN]
        assert view.eligibility(gpu(1)).eligible
        view.effective_devices()
        assert not view.eligibility(gpu(1)).eligible

    def test_a_device_the_read_did_not_hold_is_not_eligible(self):
        view = SliceView(FakeAgent({"nvidia": [gpu(0)]}), "nvidia")
        view.effective_devices()
        assert view.eligibility(gpu(5)) == Eligibility(False, SliceView.NOT_IN_INVENTORY)


class TestReplicaView:
    async def test_it_reads_its_report_and_unloads_through_the_agent(self):
        agent = FakeAgent(replicas=[_report(idle=42.0)])
        view = ReplicaView(agent, "a#1", agent.replicas()[0])
        assert (view.device, view.running, view.idle_seconds()) == (gpu(0), True, 42.0)
        await view.unload("making room for another model")
        assert agent.commands == [("unload", "a#1", "making room for another model")]

    def test_equal_by_agent_and_id_whatever_its_report_says(self):
        agent = FakeAgent()
        assert ReplicaView(agent, "a#1", _report(idle=1.0)) == ReplicaView(agent, "a#1",
                                                                           _report(idle=9.0))
        assert ReplicaView(agent, "a#1", _report()) != ReplicaView(agent, "b#2", _report())
        assert ReplicaView(agent, "a#1", _report()) != ReplicaView(FakeAgent(), "a#1",
                                                                   _report())


class Door:
    """A pool's door, writing what happens to it into the agent's own command list."""

    def __init__(self, log, busy=0):
        self.log, self.requests = log, busy

    def busy(self):
        return self.requests

    def drain(self):
        self.log.append(("door", "closed"))

    def undrain(self):
        self.log.append(("door", "opened"))


class TestPoolDrain:
    def test_the_door_closes_before_the_mark_and_the_mark_clears_before_it_opens(self):
        agent = FakeAgent(replicas=[_report()])
        drain = PoolDrain(Door(agent.commands, busy=2), agent, "a#1")
        assert drain.busy() == 2
        drain.drain()
        assert agent.replicas()[0].state is ReplicaState.DRAINING
        drain.undrain()
        assert agent.commands == [("door", "closed"), ("drain", "a#1"), ("undrain", "a#1"),
                                  ("door", "opened")]

    def test_equal_by_pool_agent_and_id(self):
        agent, door = FakeAgent(), Door([])
        assert PoolDrain(door, agent, "a#1") == PoolDrain(door, agent, "a#1")
        assert PoolDrain(door, agent, "a#1") != PoolDrain(Door([]), agent, "a#1")


class Replica:
    """What a seat starts: a replica id, and a load of its own for a seat with no agent."""

    def __init__(self, replica_id):
        self.replica_id = replica_id
        self.loaded = []

    async def load(self, device, *, offload=0.0, launched=None):
        self.loaded.append((device.id, offload))
        launched()


class TestSeats:
    async def test_placement_over_an_agent_hands_out_a_seat_that_orders_one_load(self):
        agent = FakeAgent({"nvidia": [gpu(0), gpu(1)]},
                          [ReplicaReport("z#1", "z", ReplicaState.STOPPED)])
        placement = Placement(SliceView(agent, "nvidia"), agent=agent)
        seat = await placement.place(8000, lambda: [])
        replica = Replica("z#1")
        await seat.take(replica)
        assert agent.commands == [("load", LoadOrder("z#1", gpu(1), 0.0))]
        assert replica.loaded == [] and not placement._turn.locked()

    async def test_room_is_made_through_the_agent(self):
        class Card(FakeAgent):
            """Its one card's memory is freed once its replica is unloaded."""

            async def unload(self, replica_id, reason):
                await super().unload(replica_id, reason)
                self.devices["nvidia"] = [gpu(0, total=24000)]

        agent = Card({"nvidia": [gpu(0, used=20000, total=24000)]}, [_report("a#1", idle=600.0)])
        placement = Placement(SliceView(agent, "nvidia"), agent=agent)
        resident = Resident("a", ReplicaView(agent, "a#1", agent.replicas()[0]), 20000,
                            PoolDrain(Door(agent.commands), agent, "a#1"))
        listed = [resident]

        def residents():
            return [r for r in listed if agent.reports[r.worker.replica_id].running]

        seat = await placement.place(8000, residents)
        seat.release()
        assert agent.commands == [("unload", "a#1", "making room for another model")]

    async def test_a_cpu_model_takes_its_place_through_the_agent_too(self):
        agent = FakeAgent({"cpu": [gpu(0, backend="cpu")]})
        seat = await Placement(SliceView(agent, "cpu"), agent=agent).place(
            0, lambda: [], computes=False)
        assert seat.agent is agent and seat.device.id == "cpu:0"

    async def test_a_seat_made_by_hand_starts_the_replica_in_place(self):
        released = []
        replica = Replica("m#1")
        await Seat(gpu(3), 0.1, release=lambda: released.append(True)).take(replica)
        assert replica.loaded == [("nvidia:3", 0.1)] and released == [True]
