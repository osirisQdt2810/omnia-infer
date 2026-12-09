"""``omnia-infer agent``: its argv, the run's secret taken from the environment and removed from
it (refused with exit code 2 without one), the argv ``serve`` starts it with (no secret; the swap
hook's prefix), its registration in ``COMMANDS``, and its probes' flags equal to the gateway's
for the same home."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from omnia_infer.cli import CommandLine
from omnia_infer.core.telemetry import LogSetup
from omnia_infer.inference.agents import LoadOrder
from omnia_infer.inference.agents.coordinator import AgentSpec
from omnia_infer.inference.agents.host import ReplicaBook
from omnia_infer.inference.agents.protocol import AGENT_COMMAND_ENV, AGENT_WIRE, SECRET_ENV
from omnia_infer.inference.engines import WorkerLaunch
from omnia_infer.server.bootstrap.commands import COMMANDS
from omnia_infer.server.bootstrap.commands.node.agent import AgentCommand, AgentProcess
from omnia_infer.server.bootstrap.container import Container
from tests.helpers import gpu

ARGV = ["agent", "--coordinator", "http://127.0.0.1:9", "--agent-id", "nvidia-1",
        "--slice", "nvidia", "--device", "1", "--device", "3"]


def test_its_arguments():
    args = CommandLine().parser().parse_args([*ARGV, "--home", "/somewhere",
                                              "--fake-devices", "devices.json"])
    assert (args.coordinator, args.agent_id, args.slice, args.device) == (
        "http://127.0.0.1:9", "nvidia-1", "nvidia", [1, 3])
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
                    "--device", "1"]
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
        process = AgentProcess(AgentProcess.probes("cpu", []), coordinator="", agent_id="cpu",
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
