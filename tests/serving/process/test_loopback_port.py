"""Whether a port is free, as a server binding it would ask."""

from __future__ import annotations

import socket

from omnia_infer.serving.process import LoopbackPort


def test_a_port_with_a_listener_is_taken_and_free_once_it_closes():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = LoopbackPort(listener.getsockname()[1])
        assert not port.is_free()
    assert port.is_free()


def test_any_free_port_skips_the_ones_already_taken():
    first = LoopbackPort.any_free()
    assert LoopbackPort.any_free(besides=(first,)) != first


async def test_released_returns_at_once_for_a_free_port():
    await LoopbackPort(LoopbackPort.any_free()).released(within=5.0)
