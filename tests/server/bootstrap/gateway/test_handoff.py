"""``SharedListener``: the public socket bound once (a port in use refused as one process refuses
it), listening at once, and handed to a worker: its descriptor on POSIX, shared for its pid on
Windows."""

from __future__ import annotations

import os
import socket

import pytest

from omnia_infer.server.bootstrap.gateway.handoff import SharedListener


def test_it_binds_once_and_listens_at_once():
    listener = SharedListener.bind("127.0.0.1", 0)
    try:
        assert listener.port > 0
        with socket.create_connection(("127.0.0.1", listener.port), timeout=5):
            pass  # queued in the backlog before anyone accepts
        with pytest.raises(OSError):
            SharedListener.bind("127.0.0.1", listener.port)
    finally:
        listener.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX hands over the descriptor")
def test_posix_hands_its_descriptor_over_and_shares_nothing():
    listener = SharedListener.bind("127.0.0.1", 0)
    try:
        fd = listener.inherit_fd()
        assert fd == listener.socket.fileno() and listener.share_for(os.getpid()) == ""
        adopted = SharedListener.adopt(os.dup(fd), "")
        try:
            assert adopted.getsockname() == listener.socket.getsockname()
        finally:
            adopted.close()
    finally:
        listener.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows shares the socket for a pid")
def test_windows_shares_it_for_a_pid():
    listener = SharedListener.bind("127.0.0.1", 0)
    try:
        assert listener.inherit_fd() is None
        adopted = SharedListener.adopt(None, listener.share_for(os.getpid()))
        try:
            assert adopted.getsockname() == listener.socket.getsockname()
        finally:
            adopted.close()
    finally:
        listener.close()


def test_a_worker_given_neither_cannot_adopt():
    with pytest.raises(ValueError):
        SharedListener.adopt(None, "")


async def test_renew_binds_the_same_address_once_the_old_socket_is_let_go():
    """Every OS: the old socket is closed, the address bound again as soon as no other copy
    (a draining worker's) holds it."""
    import asyncio

    listener = SharedListener.bind("127.0.0.1", 0)
    port = listener.port
    held = listener.socket.dup()  # a worker's copy, still open
    renewing = asyncio.ensure_future(listener.renew(within=60.0))
    for _ in range(3):
        await asyncio.sleep(0)
    assert listener.socket.fileno() == -1 and not renewing.done()
    held.close()
    renewed = await renewing
    try:
        assert renewed.port == port and renewed is not listener
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            pass  # listening at once
    finally:
        renewed.close()


async def test_renew_gives_up_when_the_address_stays_taken():
    listener = SharedListener.bind("127.0.0.1", 0)
    held = listener.socket.dup()
    try:
        with pytest.raises(OSError):
            await listener.renew(within=0.0)
    finally:
        held.close()
