"""The front every engine-side worker shares: it ends with the gateway that launched it."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time

from omnia_infer.engines.worker import server
from tests.helpers import posix_only


def test_it_stays_while_its_parent_does_and_exits_once_that_changes():
    parents, codes = [7, 7, 7, 1], []
    watch = server.exit_with_parent(7, exit_now=codes.append, sleep=lambda _s: None,
                                    parent_now=lambda: parents.pop(0))
    watch.join(5)
    assert codes == [0] and parents == []


@posix_only
def test_a_worker_whose_gateway_is_killed_outright_ends_by_itself(tmp_path):
    """The real thing: a launcher with a worker in a session of its own is SIGKILLed."""
    worker = textwrap.dedent("""
        import functools
        from omnia_infer.engines.worker import server
        server.exit_with_parent = functools.partial(server.exit_with_parent, interval=0.1)
        args = server.WorkerArgs("127.0.0.1", 0, 0.0)
        server.WorkerServer(type("App", (), {"ready": lambda self: True})(), args).serve_forever()
    """)
    launcher = textwrap.dedent(f"""
        import subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c", {worker!r}], start_new_session=True)
        print(child.pid, flush=True)
        time.sleep(60)
    """)
    parent = subprocess.Popen([sys.executable, "-c", launcher], stdout=subprocess.PIPE, text=True)
    pid = int(parent.stdout.readline())
    time.sleep(1.0)
    os.kill(pid, 0)  # it runs

    parent.kill()
    parent.wait(5)

    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    os.kill(pid, 9)
    raise AssertionError("the worker outlived its gateway")
