"""``omnia-infer agent``: one node agent process: as ``serve --agents per-gpu`` starts it, one per
GPU and one for the CPU (§5.5, phase 2), or on another machine, joining a gateway's ``[nodes]``
listener (phase 3); its contract is ``contracts/omnia/agent/v1/PROCESS.md``.

Holds: ``AgentCommand`` (the command, and the argv ``serve`` starts it with), ``NodeRole`` (what
makes an agent another machine's: its data port, its TLS, its token file) and ``AgentProcess``
(the agent process's composition root: its probes, its ``LocalAgent`` over a ``ReplicaBook`` of
``Worker``s, and the ``AgentRuntime`` that speaks the protocol; a node agent's proxy, ledger and
holdings too).

The run's secret (or a node's token) comes in ``OMNIA_INFER_AGENT_SECRET``, never in argv, and is
removed from the environment once read, so no engine inherits it; a node agent may read its
token from ``--token-file`` instead, again at each registration. It takes no home lock: on the
gateway's host the gateway holds it. Exit codes: 0 stopped (told to, or, this host's agent, its
coordinator gone for three leases), 2 refused (no secret, a wrong one, a protocol version the
coordinator does not serve, a node it does not take, or plain HTTP off loopback), 1 failed.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import signal
import ssl
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Mapping, Optional, Sequence, Union

from omnia_infer.bootstrap.commands.base import USAGE, Command, Failure

if TYPE_CHECKING:
    from omnia_infer.agent.host import AgentRuntime, ReplicaBook
    from omnia_infer.agent.local.in_process import LocalAgent
    from omnia_infer.coordinator.agents import AgentSpec
    from omnia_infer.coordinator.replicas.replica import Worker
    from omnia_infer.core.contracts.agent.messages import LoadOrder
    from omnia_infer.core.contracts.engine.launch import WorkerLaunch
    from omnia_infer.core.devices import DeviceProbe
    from omnia_infer.core.home import HomeLayout


@dataclasses.dataclass(frozen=True)
class NodeRole:
    """What makes an agent another machine's: the address its proxy listens on, the URL the
    gateway reaches it by ("" on loopback: the address bound), its certificate and key, the
    CA the gateway's certificate is checked against ("": the system's), and its token file."""

    host: str
    port: int
    data_url: str = ""
    tls_cert: str = ""
    tls_key: str = ""
    ca: str = ""
    token_file: Optional[Path] = None

    @property
    def loopback(self) -> bool:
        from omnia_infer.core.home import NodeSettings

        return NodeSettings(self.host, self.port).loopback

    def advertised(self, port: int) -> str:
        """The URL the gateway reaches the proxy by, once bound to ``port``."""
        if self.data_url:
            return self.data_url
        scheme = "https" if self.tls_cert else "http"
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{scheme}://{host}:{port}"

    def verify(self) -> Union[ssl.SSLContext, bool]:
        return ssl.create_default_context(cafile=self.ca) if self.ca else True

    def token(self) -> str:
        """The token file's token (read again each time); "" when it cannot be read (missing,
        or not text): the token in use is then kept."""
        try:
            return self.token_file.read_text(encoding="utf-8").strip() if self.token_file \
                else ""
        except (OSError, UnicodeDecodeError):
            return ""


class AgentCommand(Command):
    """Runs one node agent over its slices of this machine until it is stopped."""

    name = "agent"
    help = "run one node agent (serve --agents per-gpu starts these; another machine joins)"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--coordinator", required=True,
                            help="the coordinator's control URL")
        parser.add_argument("--agent-id", required=True,
                            help="its id; on another machine, its node token's name")
        parser.add_argument("--slice", required=True, action="append",
                            help="cpu, nvidia, ... (repeat for several)")
        parser.add_argument("--device", type=int, action="append", default=[],
                            help="a GPU index this agent owns (repeat; none: all)")
        parser.add_argument("--fake-devices", type=Path,
                            help="test mode: a JSON list of Device (proto3 JSON) to report "
                                 "instead of probing")
        parser.add_argument("--data-listen", metavar="HOST:PORT",
                            help="another machine's agent: where its proxy listens")
        parser.add_argument("--data-url",
                            help="the URL the gateway reaches the proxy by (https://host:port)")
        parser.add_argument("--tls-cert", default="", help="the proxy's certificate (PEM)")
        parser.add_argument("--tls-key", default="", help="the proxy's private key (PEM)")
        parser.add_argument("--ca", default="",
                            help="the CA the gateway's certificate is checked against")
        parser.add_argument("--drain-seconds", type=float, default=120.0, metavar="SECONDS",
                            help="told to stop, drain first for up to this long: nothing new "
                                 "is placed here, and it stops once it runs nothing (0: stop "
                                 "at once; serve starts its own agents so)")
        parser.add_argument("--token-file", type=Path,
                            help="read the node token from this file (again after a refusal)")
        self.add_models_dir(parser)

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.core.contracts.agent.protocol import SECRET_ENV, AgentPaths
        from omnia_infer.core.home import (
            DevicesStore,
            HomeLayout,
            LoggingStore,
            ModelsDirResolver,
            resolve_home,
        )
        from omnia_infer.core.telemetry import LogSetup

        secret = os.environ.pop(SECRET_ENV, "")
        try:
            role = self._role(args)
        except ValueError as exc:
            return Failure.usage(f"agent: {exc}").report()
        if role is not None and role.token_file is not None:
            secret = role.token() or secret
        if not secret:
            return Failure(f"{SECRET_ENV} is not set (nor --token-file): an agent is started "
                           "by serve --agents per-gpu, or with a node token",
                           code="agent_secret", exit_code=USAGE).report()
        if not AgentPaths.secure(args.coordinator):
            return Failure.usage(f"agent: --coordinator {args.coordinator} must be https "
                                 "(plain http only to a loopback address)").report()
        root = resolve_home(args.home)
        home = HomeLayout(root, ModelsDirResolver(root).resolve(args.models_dir))
        LogSetup.configure(LoggingStore(home.config_file).format())
        probes = AgentProcess.probes(args.slice, args.device, args.fake_devices)
        return AgentProcess(probes, coordinator=args.coordinator, agent_id=args.agent_id,
                            secret=secret, logs_dir=home.logs_dir,
                            user_exclusive=DevicesStore(home.config_file).exclusive(),
                            role=role, home=home,
                            drain_seconds=max(0.0, args.drain_seconds)).run()

    @staticmethod
    def _role(args: argparse.Namespace) -> Optional[NodeRole]:
        """``--data-listen`` and its company, checked; None for this host's own agent.

        Raises:
            ValueError: an address that is not ``host:port``, TLS half given, plain HTTP off
                loopback, or no ``--data-url`` off loopback.
        """
        from omnia_infer.core.contracts.agent.protocol import AgentPaths

        if not args.data_listen:
            if args.data_url or args.tls_cert or args.tls_key:
                raise ValueError("--data-url, --tls-cert and --tls-key need --data-listen")
            return None
        host, _, port = args.data_listen.rpartition(":")
        host = host[1:-1] if host.startswith("[") and host.endswith("]") else host
        if not host or not port.isdigit():
            raise ValueError(f"--data-listen must be host:port, not {args.data_listen!r}")
        if bool(args.tls_cert) != bool(args.tls_key):
            raise ValueError("--tls-cert and --tls-key go together")
        role = NodeRole(host, int(port), args.data_url or "", args.tls_cert, args.tls_key,
                        args.ca, args.token_file)
        if not role.loopback and not role.tls_cert:
            raise ValueError(f"--data-listen {args.data_listen} is off loopback: --tls-cert "
                             "and --tls-key are required")
        if not role.loopback and not role.data_url:
            raise ValueError("--data-url is required off loopback (the address the gateway "
                             "reaches this machine by)")
        if role.data_url and not AgentPaths.secure(role.data_url):
            raise ValueError(f"--data-url {role.data_url} must be https (plain http only to a "
                             "loopback address)")
        return role

    @staticmethod
    def command_line(spec: "AgentSpec", url: str, *, home: Path) -> list[str]:
        """The argv ``serve`` starts ``spec``'s agent with: this Python's ``-m omnia_infer``,
        or the JSON argv prefix in ``OMNIA_INFER_AGENT_COMMAND`` (a test runs another agent
        executable that way). No secret: that goes in the environment. ``--drain-seconds 0``:
        the server stops its own agents at once, as before 1.0."""
        from omnia_infer.core.contracts.agent.protocol import AGENT_COMMAND_ENV

        raw = os.environ.get(AGENT_COMMAND_ENV, "")
        prefix = json.loads(raw) if raw else [sys.executable, "-m", "omnia_infer"]
        argv = [*prefix, "agent", "--coordinator", url, "--agent-id", spec.agent_id,
                "--slice", spec.slice_name, "--home", str(home), "--drain-seconds", "0"]
        for index in spec.indices:
            argv += ["--device", str(index)]
        return argv


class AgentProcess:
    """One agent process, put together: what ``agent`` runs, and what tests run in process."""

    def __init__(self, probes: Mapping[str, "DeviceProbe"], *, coordinator: str, agent_id: str,
                 secret: str, logs_dir: Path, user_exclusive: bool,
                 exclusive: bool = True, role: Optional[NodeRole] = None,
                 home: Optional["HomeLayout"] = None, drain_seconds: float = 0.0) -> None:
        """``probes``: the agent's slices; ``exclusive`` and ``user_exclusive`` set their flags
        as ``Container`` sets the gateway's (``serve``'s defaults, ``[devices] exclusive``).
        ``role`` (with ``home``, whose folders a launch's tokens name): another machine's;
        ``drain_seconds``: how long being told to stop drains first (0: none)."""
        self.probes = dict(probes)
        self.coordinator = coordinator
        self.agent_id = agent_id
        self._secret = secret
        self.logs_dir = logs_dir
        self.user_exclusive = user_exclusive
        self.exclusive = exclusive
        self.role = role
        self.home = home
        self.drain_seconds = drain_seconds

    @staticmethod
    def probes(slices: Sequence[str], devices: list[int],
               fake_devices: Optional[Path] = None) -> dict[str, "DeviceProbe"]:
        """The slices an agent owns: a probe each (or, in test mode, the devices a file lists,
        of that slice's backend when there are several), a GPU's limited to ``devices`` when
        given."""
        from omnia_infer.core.devices import DEVICE_PROBES
        from omnia_infer.core.devices.base import device_probes

        device_probes()

        probes = {}
        for name in slices:
            backend = name if len(slices) > 1 else None
            probe = (_listed_devices(fake_devices, backend) if fake_devices is not None
                     else DEVICE_PROBES.get(name)())
            if devices and name != "cpu":
                probe.indices = frozenset(devices)
            probes[name] = probe
        return probes

    def replica(self, order: "LoadOrder", launch: "WorkerLaunch") -> "Worker":
        """The process a ``place`` becomes: a ``Worker`` on the order's port, with the order's
        replica id, counting the order's generation once it is launched. On another machine
        its launch names this machine's folders, and carries the ledger's mark."""
        from omnia_infer.agent.processes.orphans import OrphanLedger
        from omnia_infer.coordinator.replicas.replica import Worker
        from omnia_infer.core.contracts.engine.launch import HostPaths

        if self.role is not None and self.home is not None:
            placed = launch.placed(HostPaths(str(self.home.root), str(self.home.model_cache)))
            launch = dataclasses.replace(placed, env={**placed.env,
                                                      OrphanLedger.MARK_ENV: self.agent_id})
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
        from omnia_infer.agent.local.in_process import LocalAgent

        return LocalAgent(self.probes, exclusive=self.exclusive,
                          user_exclusive=self.user_exclusive, workers=book.processes,
                          agent_id=self.agent_id)

    async def _run(self) -> int:
        import omnia_infer
        from omnia_infer.agent.host import AgentRuntime, CoordinatorLink, ReplicaBook

        book = ReplicaBook(self.replica)
        if self.role is None:
            runtime = AgentRuntime(self.agent(book), book,
                                   CoordinatorLink(self.coordinator, self._secret),
                                   agent_id=self.agent_id, version=omnia_infer.__version__,
                                   drain_seconds=self.drain_seconds)
            self._on_stop_signals(runtime.stop)
            return await runtime.run()
        return await self._run_node(book)

    async def _run_node(self, book: "ReplicaBook") -> int:
        """Another machine's agent: own its id on this home, end what its last run left, point
        its engines at this version's worker code, open its proxy, then run the protocol; the
        proxy closes once every replica is unloaded."""
        from omnia_infer.core.home import HomeInUse, HomeLock

        role, home = self.role, self.home
        # One agent per id and home: a second must never sweep the first one's live engines.
        owned = HomeLock(home.agent_lock_file(self.agent_id))
        try:
            owned.acquire(role.port)
        except HomeInUse as exc:
            return Failure(f"agent {self.agent_id} already runs on this home: {exc}",
                           code="agent_in_use").report()
        try:
            return await self._own_node(book, home, role)
        finally:
            owned.release()

    async def _own_node(self, book: "ReplicaBook", home: "HomeLayout", role: NodeRole) -> int:
        """The node's life, its id owned."""
        import omnia_infer
        from omnia_infer.agent.host import AgentRuntime, CoordinatorLink, ReplicaProxy
        from omnia_infer.agent.host.holdings import Holdings
        from omnia_infer.agent.processes.orphans import OrphanLedger
        from omnia_infer.bootstrap.listener import SideListener
        from omnia_infer.core.devices import MachineProbe
        from omnia_infer.core.devices.compatibility.environment import Environment
        from omnia_infer.core.process.base import ProcessTree
        from omnia_infer.library.install.engine import EngineInstaller
        from omnia_infer.library.install.state import InstallRecord, ModelLibrary

        ledger = OrphanLedger(home.agent_ledger_file(self.agent_id), self.agent_id,
                              ProcessTree.for_platform())
        ledger.sweep()
        engines = InstallRecord(home.install_record_file)
        report = await asyncio.to_thread(MachineProbe().report)
        # What the gateway sends names our worker code as this version does; an engine prepared
        # by an older one is not prepared again, and would look in that one's copy.
        installer = EngineInstaller(home.root, home.model_cache, omnia_infer.__version__,
                                    Path(omnia_infer.__file__).parent)
        await asyncio.to_thread(installer.take_over, engines, Environment.from_report(report))
        await asyncio.to_thread(installer.refresh_worker_package, engines.read())
        holdings = Holdings(engines, ModelLibrary(home.library_file), home.model_cache)
        runtime: Optional["AgentRuntime"] = None
        proxy = ReplicaProxy(book, lambda: runtime.data_token if runtime is not None else "")
        listener = SideListener(proxy, host=role.host, port=role.port, certfile=role.tls_cert,
                                keyfile=role.tls_key)
        try:
            port = await listener.start()
        except OSError as exc:
            await proxy.aclose()
            return Failure(f"agent: {role.host}:{role.port} cannot be listened on: {exc}",
                           code="port_in_use").report()
        try:
            runtime = AgentRuntime(
                self.agent(book), book,
                CoordinatorLink(self.coordinator, self._secret, verify=role.verify()),
                agent_id=self.agent_id, version=omnia_infer.__version__, remote=True,
                data_url=role.advertised(port),
                platform=Environment.from_report(report).platform.family,
                holdings=holdings.read, token=role.token if role.token_file else None,
                ledger=ledger, drain_seconds=self.drain_seconds)
            self._on_stop_signals(runtime.stop)
            return await runtime.run()
        finally:
            await listener.stop()
            await proxy.aclose()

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


def _listed_devices(path: Path, backend: Optional[str] = None) -> "DeviceProbe":
    """Test mode's probe: the devices a JSON file lists (``--fake-devices``), those of
    ``backend`` only when given, read again at each look, so a test may change them under a
    running agent."""
    from omnia_infer.core.contracts.agent.protocol import AGENT_WIRE
    from omnia_infer.core.devices import Device, DeviceProbe

    class ListedDevices(DeviceProbe):
        registry_name = "listed"

        @classmethod
        def available(cls) -> bool:
            return True

        def list_devices(self) -> list[Device]:
            listed = json.loads(path.read_text(encoding="utf-8"))
            devices = [AGENT_WIRE.decode(Device, item) for item in listed]
            return [d for d in devices if backend is None or d.backend == backend]

    return ListedDevices()
