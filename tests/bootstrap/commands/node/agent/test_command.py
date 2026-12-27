"""``omnia-infer agent``: its argv, the run's secret taken from the environment and removed from
it (refused with exit code 2 without one), the argv ``serve`` starts it with (no secret; the swap
hook's prefix), its registration in ``COMMANDS``, and its probes' flags equal to the gateway's
for the same home."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from omnia_infer.agent.host import ReplicaBook
from omnia_infer.bootstrap.commands import COMMANDS
from omnia_infer.bootstrap.commands.node.agent.command import AgentCommand, AgentProcess
from omnia_infer.bootstrap.container import Container
from omnia_infer.cli import CommandLine
from omnia_infer.coordinator.agents import AgentSpec
from omnia_infer.core.contracts.agent.messages import LoadOrder
from omnia_infer.core.contracts.agent.protocol import AGENT_COMMAND_ENV, AGENT_WIRE, SECRET_ENV
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.telemetry import LogSetup
from tests.helpers import gpu

ARGV = ["agent", "--coordinator", "http://127.0.0.1:9", "--agent-id", "nvidia-1",
        "--slice", "nvidia", "--device", "1", "--device", "3"]


def test_its_arguments():
    args = CommandLine().parser().parse_args([*ARGV, "--home", "/somewhere",
                                              "--fake-devices", "devices.json"])
    assert (args.coordinator, args.agent_id, args.slice, args.device) == (
        "http://127.0.0.1:9", "nvidia-1", ["nvidia"], [1, 3])
    assert args.fake_devices == Path("devices.json") and args.home == "/somewhere"


def test_without_the_secret_it_is_refused_with_code_2(monkeypatch, capsys):
    monkeypatch.delenv(SECRET_ENV, raising=False)
    assert CommandLine().run(ARGV) == 2
    line = json.loads(capsys.readouterr().out.strip())
    assert line["event"] == "error" and line["code"] == "agent_secret"


def test_the_secret_is_taken_out_of_the_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(LogSetup, "configure", staticmethod(lambda fmt: None))
    monkeypatch.setenv(SECRET_ENV, "s3cret")
    seen = {}

    def run(process):
        seen["secret"], seen["environ"] = process._secret, SECRET_ENV in os.environ
        seen["probe"] = process.probes["nvidia"]
        return 0

    monkeypatch.setattr(AgentProcess, "run", run)
    devices = tmp_path / "devices.json"
    devices.write_text(json.dumps([AGENT_WIRE.encode(gpu(i)) for i in range(4)]))
    assert CommandLine().run([*ARGV, "--home", str(tmp_path),
                              "--fake-devices", str(devices)]) == 0
    assert seen["secret"] == "s3cret" and seen["environ"] is False
    assert [d.index for d in seen["probe"].effective_devices()] == [1, 3]


def test_the_command_line_serve_starts_it_with_holds_no_secret(monkeypatch, tmp_path):
    monkeypatch.setenv(SECRET_ENV, "s3cret")
    monkeypatch.delenv(AGENT_COMMAND_ENV, raising=False)
    argv = AgentCommand.command_line(AgentSpec("nvidia-1", "nvidia", (1,)), "http://h:1",
                                     home=tmp_path)
    assert argv == [sys.executable, "-m", "omnia_infer", "agent", "--coordinator", "http://h:1",
                    "--agent-id", "nvidia-1", "--slice", "nvidia", "--home", str(tmp_path),
                    "--drain-seconds", "0", "--device", "1"]  # serve's own stop at once
    assert all("s3cret" not in arg for arg in argv)


def test_the_swap_hook_replaces_the_executable(monkeypatch, tmp_path):
    monkeypatch.setenv(AGENT_COMMAND_ENV, json.dumps(["/opt/other-agent", "--verbose"]))
    argv = AgentCommand.command_line(AgentSpec("cpu", "cpu"), "http://h:1", home=tmp_path)
    assert argv[:3] == ["/opt/other-agent", "--verbose", "agent"]


def test_it_is_a_registered_command():
    assert AgentCommand in COMMANDS and AgentCommand.name == "agent"


def test_its_probe_flags_equal_the_gateways_for_the_same_home(tmp_path):
    for exclusive in ("true", "false"):
        home = tmp_path / exclusive
        home.mkdir()
        (home / "config.toml").write_text(f"[devices]\nexclusive = {exclusive}\n")
        container = Container(home)
        gateway = container.model_manager.probes["cpu"]
        process = AgentProcess(AgentProcess.probes(["cpu"], []), coordinator="", agent_id="cpu",
                               secret="", logs_dir=tmp_path,
                               user_exclusive=container.devices_store.exclusive())
        process.agent(ReplicaBook(process.replica))
        agent = process.probes["cpu"]
        assert (agent.exclusive, agent.user_exclusive) == (gateway.exclusive,
                                                           gateway.user_exclusive)


def test_a_place_becomes_a_worker_counting_the_orders_generation(tmp_path):
    process = AgentProcess({}, coordinator="", agent_id="cpu", secret="", logs_dir=tmp_path,
                           user_exclusive=True)
    launch = WorkerLaunch(argv=("engine",))
    worker = process.replica(LoadOrder("m#7", gpu(0), model="m", generation=3, port=4100),
                             launch)
    assert (worker.replica_id, worker.model_id, worker.port) == ("m#7", "m", 4100)
    assert worker.generation == 2, "its launch counts it up to the order's"
    assert worker._launch_factory(4100, gpu(0), 0.0) is launch


NODE = ["agent", "--coordinator", "https://gw.example:8723", "--agent-id", "gpu-b",
        "--slice", "nvidia", "--slice", "cpu"]


def _captured_run(monkeypatch):
    monkeypatch.setattr(LogSetup, "configure", staticmethod(lambda fmt: None))
    seen = {}

    def run(process):
        seen["process"] = process
        return 0

    monkeypatch.setattr(AgentProcess, "run", run)
    return seen


def test_a_node_agents_arguments(monkeypatch, tmp_path):
    seen = _captured_run(monkeypatch)
    token = tmp_path / "token"
    token.write_text("node-t0ken\n")
    devices = tmp_path / "devices.json"
    devices.write_text(json.dumps([AGENT_WIRE.encode(gpu(0)),
                                   AGENT_WIRE.encode(gpu(0, backend="cpu"))]))
    monkeypatch.delenv(SECRET_ENV, raising=False)
    assert CommandLine().run([*NODE, "--home", str(tmp_path), "--fake-devices", str(devices),
                              "--data-listen", "0.0.0.0:8724",
                              "--data-url", "https://gpu-b.example:8724",
                              "--tls-cert", "n.pem", "--tls-key", "n.key", "--ca", "ca.pem",
                              "--token-file", str(token), "--models-dir",
                              str(tmp_path / "w")]) == 0
    process = seen["process"]
    assert process._secret == "node-t0ken" and process.role.token() == "node-t0ken"
    assert (process.role.host, process.role.port, process.role.data_url) == (
        "0.0.0.0", 8724, "https://gpu-b.example:8724")
    assert process.home.model_cache == tmp_path / "w"
    assert {name: [d.id for d in p.effective_devices()]
            for name, p in process.probes.items()} == {"nvidia": ["nvidia:0"], "cpu": ["cpu:0"]}


@pytest.mark.parametrize("extra, why", [
    (["--data-listen", "0.0.0.0:8724", "--data-url", "https://n.example:8724"], "tls-cert"),
    (["--data-listen", "0.0.0.0:8724", "--tls-cert", "c", "--tls-key", "k"], "--data-url"),
    (["--data-listen", "0.0.0.0:8724", "--tls-cert", "c", "--tls-key", "k", "--data-url",
      "http://n.example:8724"], "must be https"),
    (["--data-listen", "127.0.0.1:8724", "--tls-cert", "c"], "go together"),
    (["--data-listen", "8724"], "host:port"),
    (["--data-url", "https://n.example:8724"], "need --data-listen"),
])
def test_a_node_agent_misconfigured_is_refused_with_code_2(monkeypatch, capsys, extra, why):
    monkeypatch.setenv(SECRET_ENV, "t")
    assert CommandLine().run([*NODE, *extra]) == 2
    assert why in json.loads(capsys.readouterr().out.strip())["message"]


def test_plain_http_to_another_machine_is_refused_with_code_2(monkeypatch, capsys):
    monkeypatch.setenv(SECRET_ENV, "t")
    argv = ["agent", "--coordinator", "http://gw.example:8723", "--agent-id", "gpu-b",
            "--slice", "cpu", "--data-listen", "127.0.0.1:0"]
    assert CommandLine().run(argv) == 2
    assert "must be https" in json.loads(capsys.readouterr().out.strip())["message"]


def test_on_loopback_the_bound_address_is_advertised(tmp_path):
    from omnia_infer.bootstrap.commands.node.agent.command import NodeRole

    assert NodeRole("127.0.0.1", 0).advertised(40123) == "http://127.0.0.1:40123"
    assert NodeRole("::1", 0, tls_cert="c").advertised(5) == "https://[::1]:5"
    assert NodeRole("0.0.0.0", 1, "https://n.example:1").advertised(1) == "https://n.example:1"
    assert NodeRole("127.0.0.1", 0, token_file=tmp_path / "missing").token() == ""
    (tmp_path / "garbled").write_bytes(b"\xff\xfe\xfa")
    assert NodeRole("127.0.0.1", 0, token_file=tmp_path / "garbled").token() == ""


def test_a_node_agents_place_runs_with_its_own_folders_and_the_mark(tmp_path):
    from omnia_infer.bootstrap.commands.node.agent.command import NodeRole
    from omnia_infer.core.home import HomeLayout

    home = HomeLayout(tmp_path / "home", tmp_path / "weights")
    process = AgentProcess({}, coordinator="", agent_id="gpu-b", secret="", logs_dir=tmp_path,
                           user_exclusive=True, role=NodeRole("127.0.0.1", 0), home=home)
    launch = WorkerLaunch(argv=("${OMNIA_HOME}/engines/x/bin/x", "${OMNIA_MODELS}/text/m"))
    worker = process.replica(LoadOrder("m#7", gpu(0), model="m", generation=1, port=4100),
                             launch)
    placed = worker._launch_factory(4100, gpu(0), 0.0)
    assert placed.argv == (f"{home.root}/engines/x/bin/x", f"{home.model_cache}/text/m")
    assert placed.env["OMNIA_INFER_AGENT_RUN"] == "gpu-b"


async def test_a_second_node_agent_of_the_same_id_never_sweeps_the_first_ones(tmp_path,
                                                                             monkeypatch,
                                                                             capsys):
    from omnia_infer.agent.processes.orphans import OrphanLedger
    from omnia_infer.bootstrap.commands.node.agent.command import NodeRole
    from omnia_infer.core.home import HomeLayout, HomeLock

    swept = []
    monkeypatch.setattr(OrphanLedger, "sweep", lambda ledger: swept.append(1) or 0)
    home = HomeLayout(tmp_path)
    home.ensure()
    first = HomeLock(home.agent_lock_file("gpu-b"))
    first.acquire(8724)
    try:
        process = AgentProcess({}, coordinator="https://127.0.0.1:9", agent_id="gpu-b",
                               secret="t", logs_dir=tmp_path, user_exclusive=True,
                               role=NodeRole("127.0.0.1", 0), home=home)
        assert await process._run_node(ReplicaBook(process.replica)) == 1
    finally:
        first.release()
    assert swept == [] and "already runs" in capsys.readouterr().err


async def test_engines_an_older_version_prepared_run_this_version_s_code_before_it_joins(
        tmp_path, monkeypatch):
    """A gateway names our worker code by this version's module paths, and an engine is not
    prepared again after an upgrade: its environment still names the older version's copy."""
    from omnia_infer.agent.host import AgentRuntime
    from omnia_infer.bootstrap.commands.node.agent.command import NodeRole
    from omnia_infer.core.home import HomeLayout
    from omnia_infer.engines.launch import OUR_CODE_PTH, EngineEnv
    from omnia_infer.library.install.state import InstallRecord

    home = HomeLayout(tmp_path / "home", tmp_path / "weights")
    home.ensure()
    env = EngineEnv(home.engine_dir("silero") / "env", home.model_cache)
    older = home.runtime_dir / "worker-pkg" / "1.6.0"
    for folder in (env.python.parent, env.site_dir, older / "omnia_infer" / "workers"):
        folder.mkdir(parents=True)
    env.python.write_text("")
    (env.site_dir / OUR_CODE_PTH).write_text(str(older), encoding="utf-8")
    record = InstallRecord(home.install_record_file)
    record.mark_installed("silero", "cpu", "sha", "1.6.0")
    record.adopt("llamacpp", ("cpu",), "1.6.0")  # a binary: it runs none of our code
    joined_with = []

    async def join(_runtime):
        joined_with.append(env.our_code)
        return 0

    monkeypatch.setattr(AgentRuntime, "run", join)
    # This process is pytest's: on Windows the handlers would stay after the loop they call.
    monkeypatch.setattr(AgentProcess, "_on_stop_signals", staticmethod(lambda stop: None))
    process = AgentProcess({}, coordinator="https://127.0.0.1:9", agent_id="gpu-b", secret="t",
                           logs_dir=tmp_path, user_exclusive=True,
                           role=NodeRole("127.0.0.1", 0), home=home)
    assert await process._run_node(ReplicaBook(process.replica)) == 0
    (copy,) = joined_with
    assert copy != older and (copy / "omnia_infer/engines/worker/__main__.py").is_file()
