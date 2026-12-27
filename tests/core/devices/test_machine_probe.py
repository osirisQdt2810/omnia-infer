"""``MachineProbe``: ``/admin/machine`` says, per GPU, whether a new model may start on it under
``[devices] exclusive`` and why, naming no other user."""

from __future__ import annotations

from omnia_infer.core.devices import Device, DeviceProbe, MachineProbe
from omnia_infer.core.devices.machine.host import Host


class _TwoCards(DeviceProbe):
    registry_name = "nvidia"
    accelerator = "cuda"

    @classmethod
    def available(cls):
        return True

    def list_devices(self):
        return [Device("nvidia", 0, "A5000", 24564, owners_known=True, foreign_apps=1),
                Device("nvidia", 1, "A5000", 24564, owners_known=True, own_apps=2)]


def _gpus(**kwargs):
    return MachineProbe([_TwoCards], Host("linux", "x86_64"), **kwargs).report().gpus


def test_each_gpu_says_whether_it_is_eligible_and_why():
    assert [(g.id, g.eligible, g.eligibility) for g in _gpus()] == [
        ("nvidia:0", False, "in use by another user"),
        ("nvidia:1", True, "only this server's own processes")]


def test_turned_off_every_gpu_is_eligible_and_it_says_so():
    assert all(g.eligible and "exclusive = false" in g.eligibility
               for g in _gpus(user_exclusive=False))
