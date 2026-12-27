"""``Device.node``: an id without a node is this machine's own, unchanged; a coordinator of several
machines qualifies it with the node, and nothing else about the device changes."""

from __future__ import annotations

import dataclasses

from omnia_infer.core.devices import Device


def test_an_id_without_a_node_is_unchanged():
    assert Device("nvidia", 1, "card", 24564).id == "nvidia:1"


def test_a_node_qualifies_the_id():
    device = Device("nvidia", 1, "card", 24564, node="gpu-b")
    assert device.id == "gpu-b/nvidia:1"
    assert dataclasses.replace(device, node="").id == "nvidia:1"


def test_the_node_is_part_of_what_the_device_is():
    assert Device("cpu", 0, "cpu", 1, node="gpu-b") != Device("cpu", 0, "cpu", 1)
