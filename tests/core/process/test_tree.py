"""Each operating system gets the tree that can hold its processes; a POSIX child is given the
descriptors it is passed, and no other."""

from __future__ import annotations

import os
import types

import pytest

from omnia_infer.core.process import PosixProcessGroup, ProcessTree, WindowsJob
from omnia_infer.core.process import tree as tree_module


@pytest.mark.parametrize("name, expected", [("nt", WindowsJob), ("posix", PosixProcessGroup)])
def test_the_platform_picks_the_tree(monkeypatch, name, expected):
    monkeypatch.setattr(tree_module, "os", types.SimpleNamespace(name=name))
    assert ProcessTree.for_platform() is expected


@pytest.mark.skipif(os.name == "nt", reason="POSIX passes descriptors; Windows shares sockets")
async def test_a_child_accepts_on_the_listener_it_inherits_and_nothing_else():
    """``pass_fds``: a gateway worker is given the listening socket's descriptor alone."""
    import asyncio
    import socket
    import subprocess
    import sys

    from omnia_infer.core.process.tree import ProcessTree

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    other = socket.socket()
    script = ("import socket, sys\n"
              "s = socket.socket(fileno=int(sys.argv[1]))\n"
              "c, _ = s.accept(); c.sendall(b'hello'); c.close()\n"
              "try:\n    socket.socket(fileno=int(sys.argv[2]))\n    print('leaked')\n"
              "except OSError:\n    print('alone')\n")
    tree = ProcessTree.for_platform().launch(
        [sys.executable, "-c", script, str(listener.fileno()), str(other.fileno())],
        env=dict(os.environ), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        pass_fds=(listener.fileno(),))
    try:
        reader, writer = await asyncio.open_connection(*listener.getsockname())
        assert await asyncio.wait_for(reader.read(), 30) == b"hello"
        writer.close()
        assert await tree.exited(within=30)
        assert tree.leader.stdout.read().strip() == b"alone"
    finally:
        tree.kill()
        listener.close()
        other.close()
