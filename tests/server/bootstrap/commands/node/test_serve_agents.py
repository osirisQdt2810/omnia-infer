"""``serve --agents per-gpu`` as a real process on a scratch home: its agents start as its
children and register (the CPU's, at least, within seconds); stopped (gracefully on POSIX, at once
on Windows, where its jobs end them), it leaves no agent behind. ``--gpus`` is a list of
indices."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time

import pytest

from omnia_infer.cli import CommandLine
from tests.helpers import free_port

#: How long a slow CI runner may take to start the gateway and its agents.
START_SECONDS = 60.0


def _alive(pid: int) -> bool:
    if sys.platform == "win32":
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True,
                                text=True).stdout
        return str(pid) in listed
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait(condition, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.1)
    return condition()


def test_gpus_is_a_list_of_indices():
    parser = CommandLine().parser()
    assert parser.parse_args(["serve", "--gpus", "0,2"]).gpus == (0, 2)
    assert parser.parse_args(["serve"]).gpus is None
    assert parser.parse_args(["serve"]).agents == "local"
    for bad in ("x", "1,,2", "-1"):
        with pytest.raises(SystemExit):
            parser.parse_args(["serve", "--gpus", bad])
    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "--agents", "everywhere"])


def test_serve_starts_its_agents_and_leaves_none_behind(tmp_path):
    log = tmp_path / "serve.log"
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    with open(log, "wb") as out:
        serve = subprocess.Popen(
            [sys.executable, "-m", "omnia_infer", "serve", "--agents", "per-gpu", "--home",
             str(tmp_path / "home"), "--port", str(free_port())],
            stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            creationflags=flags)
    try:
        assert _wait(lambda: "agent cpu registered" in log.read_text(errors="replace"),
                     START_SECONDS), log.read_text(errors="replace")
        pids = [int(p) for p in re.findall(r"agent \S+ started \(pid (\d+)\)",
                                           log.read_text(errors="replace"))]
        assert pids and all(_alive(pid) for pid in pids)
        if sys.platform == "win32":
            serve.kill()  # its jobs close with it: every agent ends with them
        else:
            serve.send_signal(signal.SIGTERM)
        code = serve.wait(timeout=60)
        if sys.platform != "win32":
            # uvicorn ends a SIGTERM'd server by the signal again, once it has shut down.
            assert code in (0, -signal.SIGTERM), log.read_text(errors="replace")
            assert "Application shutdown complete" in log.read_text(errors="replace")
        assert _wait(lambda: not any(_alive(pid) for pid in pids), 30)
    finally:
        if serve.poll() is None:
            serve.kill()
            serve.wait()


def test_none_is_a_layout_and_needs_nodes(tmp_path, capsys):
    assert CommandLine().parser().parse_args(["serve", "--agents", "none"]).agents == "none"
    assert CommandLine().run(["serve", "--agents", "none", "--home", str(tmp_path)]) == 1
    assert "[nodes] listen" in capsys.readouterr().err


def test_a_taken_nodes_port_stops_serve_with_code_3(tmp_path, capsys):
    import socket

    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    taken.listen()
    port = taken.getsockname()[1]
    (tmp_path / "config.toml").write_text(f'[nodes]\nlisten = "127.0.0.1:{port}"\n')
    try:
        code = CommandLine().run(["serve", "--agents", "none", "--home", str(tmp_path),
                                  "--port", str(free_port())])
    finally:
        taken.close()
    assert code == 3 and f"127.0.0.1:{port} is in use" in capsys.readouterr().err


def test_a_nodes_certificate_that_cannot_be_read_stops_serve_with_a_config_error(tmp_path,
                                                                                capsys):
    cert, key = (tmp_path / "missing.pem").as_posix(), (tmp_path / "missing.key").as_posix()
    (tmp_path / "config.toml").write_text(
        f'[nodes]\nlisten = "0.0.0.0:{free_port()}"\ntls_cert = "{cert}"\ntls_key = "{key}"\n')
    code = CommandLine().run(["serve", "--agents", "none", "--home", str(tmp_path),
                              "--port", str(free_port())])
    out = capsys.readouterr()
    assert code == 1 and "tls_cert/tls_key cannot be used" in out.err
