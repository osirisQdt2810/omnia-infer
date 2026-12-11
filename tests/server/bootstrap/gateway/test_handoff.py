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
