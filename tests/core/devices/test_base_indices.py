"""``DeviceProbe.indices`` (``serve --gpus``): the devices a server may use are only those, while
``list_devices`` (``/admin/machine``) still lists every one; and each eligibility carries its
reason as a code."""

from __future__ import annotations

import dataclasses

import pytest

from omnia_infer.core.devices import Eligibility, EligibilityCode
from tests.helpers import fake_probe, gpu


def test_without_indices_every_device_is_used():
    probe = fake_probe([gpu(0), gpu(1), gpu(2)])
    assert [d.index for d in probe.effective_devices()] == [0, 1, 2]


def test_indices_keep_only_those_devices():
    probe = fake_probe([gpu(0), gpu(1), gpu(2)])
    probe.indices = frozenset({0, 2})
    assert [d.index for d in probe.effective_devices()] == [0, 2]
    assert [d.index for d in probe.list_devices()] == [0, 1, 2]


def test_a_device_left_out_is_never_picked():
    probe = fake_probe([gpu(0), gpu(1)])
    probe.indices = frozenset({0})
    assert probe.pick(100).index == 0


@pytest.mark.parametrize("device, user_exclusive, code", [
    (gpu(0), False, EligibilityCode.OFF),
    (gpu(0), True, EligibilityCode.UNSEEN),
    (dataclasses.replace(gpu(0), owners_known=True), True, EligibilityCode.IDLE),
    (dataclasses.replace(gpu(0), owners_known=True, own_apps=1), True, EligibilityCode.OURS),
    (dataclasses.replace(gpu(0), owners_known=True, foreign_apps=1), True,
     EligibilityCode.FOREIGN),
])
def test_each_eligibility_carries_its_code(device, user_exclusive, code):
    assert device.eligibility(user_exclusive).code is code


def test_the_code_is_not_compared():
    assert Eligibility(True, Eligibility.OFF, EligibilityCode.OFF) == Eligibility(
        True, Eligibility.OFF)
