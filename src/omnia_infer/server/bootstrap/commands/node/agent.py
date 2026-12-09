"""``omnia-infer agent``: one node agent process (§5.5, phase 2), as ``serve --agents per-gpu``
starts it, one per GPU and one for the CPU; its contract is
``contracts/omnia/agent/v1/PROCESS.md``.

Holds: ``AgentCommand`` (the command, and the argv ``serve`` starts it with) and ``AgentProcess``
(the agent process's composition root: its probes, its ``LocalAgent`` over a ``ReplicaBook`` of
``Worker``s, and the ``AgentRuntime`` that speaks the protocol).

The run's secret comes in ``OMNIA_INFER_AGENT_SECRET``, never in argv, and is removed from the
environment once read, so no engine inherits it. It takes no home lock: the gateway holds it.
Exit codes: 0 stopped (told to, or its coordinator gone for three leases), 2 refused (no
secret, a wrong one, or a protocol version the coordinator does not serve), 1 failed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Mapping, Optional

from omnia_infer.server.bootstrap.commands.base import USAGE, Command, Failure

if TYPE_CHECKING:
    from omnia_infer.devices import DeviceProbe
    from omnia_infer.inference.agents import LoadOrder, LocalAgent
    from omnia_infer.inference.agents.coordinator import AgentSpec
    from omnia_infer.inference.agents.host import ReplicaBook
    from omnia_infer.inference.engines.launch import WorkerLaunch
    from omnia_infer.inference.serving import Worker


class AgentCommand(Command):
    """Runs one node agent over one slice of this machine until it is stopped."""

    name = "agent"
    help = "run one node agent (serve --agents per-gpu starts these)"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--coordinator", required=True,
                            help="the coordinator's control URL")
        parser.add_argument("--agent-id", required=True)
        parser.add_argument("--slice", required=True, help="cpu, nvidia, ...")
        parser.add_argument("--device", type=int, action="append", default=[],
                            help="a device index this agent owns (repeat; none: all)")
        parser.add_argument("--fake-devices", type=Path,
                            help="test mode: a JSON list of Device (proto3 JSON) to report "
                                 "instead of probing")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.core.home import DevicesStore, HomeLayout, LoggingStore, resolve_home
        from omnia_infer.core.telemetry import LogSetup
        from omnia_infer.inference.agents.protocol import SECRET_ENV

        secret = os.environ.pop(SECRET_ENV, "")
        if not secret:
            return Failure(f"{SECRET_ENV} is not set: an agent is started by serve "
                           "--agents per-gpu", code="agent_secret", exit_code=USAGE).report()
        home = HomeLayout(resolve_home(args.home))
        LogSetup.configure(LoggingStore(home.config_file).format())
        probes = AgentProcess.probes(args.slice, args.device, args.fake_devices)
        return AgentProcess(probes, coordinator=args.coordinator, agent_id=args.agent_id,
                            secret=secret, logs_dir=home.logs_dir,
                            user_exclusive=DevicesStore(home.config_file).exclusive()).run()

    @staticmethod
    def command_line(spec: "AgentSpec", url: str, *, home: Path) -> list[str]:
        """The argv ``serve`` starts ``spec``'s agent with: this Python's ``-m omnia_infer``,
        or the JSON argv prefix in ``OMNIA_INFER_AGENT_COMMAND`` (a test runs another agent
        executable that way). No secret: that goes in the environment."""
        from omnia_infer.inference.agents.protocol import AGENT_COMMAND_ENV

        raw = os.environ.get(AGENT_COMMAND_ENV, "")
        prefix = json.loads(raw) if raw else [sys.executable, "-m", "omnia_infer"]
        argv = [*prefix, "agent", "--coordinator", url, "--agent-id", spec.agent_id,
                "--slice", spec.slice_name, "--home", str(home)]
        for index in spec.indices:
            argv += ["--device", str(index)]
        return argv


class AgentProcess:
    """One agent process, put together: what ``agent`` runs, and what tests run in process."""

    def __init__(self, probes: Mapping[str, "DeviceProbe"], *, coordinator: str, agent_id: str,
                 secret: str, logs_dir: Path, user_exclusive: bool,
                 exclusive: bool = True) -> None:
        """``probes``: the agent's slices; ``exclusive`` and ``user_exclusive`` set their flags
        as ``Container`` sets the gateway's (``serve``'s defaults, ``[devices] exclusive``)."""
        self.probes = dict(probes)
        self.coordinator = coordinator
        self.agent_id = agent_id
        self._secret = secret
        self.logs_dir = logs_dir
        self.user_exclusive = user_exclusive
        self.exclusive = exclusive

    @staticmethod
    def probes(slice_name: str, devices: list[int],
               fake_devices: Optional[Path] = None) -> dict[str, "DeviceProbe"]:
        """The one slice an agent owns: its probe (or, in test mode, the devices a file
        lists), limited to ``devices`` when given."""
        from omnia_infer.devices import DEVICE_PROBES
        from omnia_infer.devices import probes as _probes  # noqa: F401 - registers the probes

        probe = (_listed_devices(fake_devices) if fake_devices is not None
                 else DEVICE_PROBES.get(slice_name)())
        if devices:
            probe.indices = frozenset(devices)
        return {slice_name: probe}

    def replica(self, order: "LoadOrder", launch: "WorkerLaunch") -> "Worker":
        """The process a ``place`` becomes: a ``Worker`` on the order's port, with the order's
        replica id, counting the order's generation once it is launched."""
        from omnia_infer.inference.serving import Worker

        worker = Worker(order.model, lambda port, device, offload: launch, order.port,
                        self.logs_dir)
        worker.replica_id, worker.generation = order.replica_id, max(0, order.generation - 1)
        return worker

    def run(self) -> int:
        """Until stopped (SIGTERM, CTRL_BREAK), orphaned or refused; the exit code."""
        return asyncio.run(self._run())

    def agent(self, book: "ReplicaBook") -> "LocalAgent":
        """The agent over its slices, supervising what ``book`` holds; its probes' flags set as
        the gateway's own would be."""
        from omnia_infer.inference.agents import LocalAgent

        return LocalAgent(self.probes, exclusive=self.exclusive,
                          user_exclusive=self.user_exclusive, workers=book.processes,
                          agent_id=self.agent_id)

    async def _run(self) -> int:
        import omnia_infer
        from omnia_infer.inference.agents.host import AgentRuntime, CoordinatorLink, ReplicaBook

        book = ReplicaBook(self.replica)
        runtime = AgentRuntime(self.agent(book), book,
                               CoordinatorLink(self.coordinator, self._secret),
                               agent_id=self.agent_id, version=omnia_infer.__version__)
        self._on_stop_signals(runtime.stop)
        return await runtime.run()

    @staticmethod
    def _on_stop_signals(stop: Callable[[], None]) -> None:
        """SIGTERM/SIGINT (POSIX) or CTRL_BREAK/CTRL_C (Windows) stop the runtime gracefully."""
        loop = asyncio.get_running_loop()
        if sys.platform == "win32":
            for sig in (signal.SIGBREAK, signal.SIGINT):  # type: ignore[attr-defined]
                signal.signal(sig, lambda *_args: loop.call_soon_threadsafe(stop))
            return
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            loop.add_signal_handler(sig, stop)


def _listed_devices(path: Path) -> "DeviceProbe":
    """Test mode's probe: the devices a JSON file lists (``--fake-devices``), read again at each
    look, so a test may change them under a running agent."""
    from omnia_infer.devices import Device, DeviceProbe
    from omnia_infer.inference.agents.protocol import AGENT_WIRE

    class ListedDevices(DeviceProbe):
        registry_name = "listed"

        @classmethod
        def available(cls) -> bool:
            return True

        def list_devices(self) -> list[Device]:
            listed = json.loads(path.read_text(encoding="utf-8"))
            return [AGENT_WIRE.decode(Device, item) for item in listed]

    return ListedDevices()
