"""``omnia-infer gateway``: one gateway worker process (0.18, D27-D30), as ``serve`` starts them
when ``[gateway] workers`` is above 1; its contract is
``contracts/omnia/gateway/v1/PROCESS.md``.

Holds: ``GatewayCommand`` (the command, and the argv ``serve`` starts it with) and
``GatewayWorkerProcess`` (the worker's composition root: its channel to the supervisor, the
route table it watches, its quota gate, its ``InferenceService`` over a ``BrokeredForwarder``
and a ``TableResolver``, its hot app beside the relay, and uvicorn on the shared socket).

The run's secret comes in ``OMNIA_INFER_GATEWAY_SECRET``, never in argv, and is removed from the
environment once read. It takes no home lock: the supervisor holds it. Exit codes: 0 drained (or
its supervisor gone), 2 refused, 1 failed, 4 its listener lost (an accept failed on the shared
socket, which this process then closed: the supervisor binds the socket again, 1.0).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import ssl
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

from omnia_infer.server.bootstrap.commands.base import USAGE, Command, Failure

if TYPE_CHECKING:
    from omnia_infer.client.schemas.values import ModelRef
    from omnia_infer.core.home import HomeLayout
    from omnia_infer.inference.serving.gateway.messages import Welcome
    from omnia_infer.inference.serving.quota import QuotaGate
    from omnia_infer.inference.serving.routing.table.source import RouteTableSource
    from omnia_infer.server.bootstrap.gateway.fleet import GatewayWorkerSpec

_LOG = logging.getLogger(__name__)
#: The run's secret, in a worker's environment.
SECRET_ENV = "OMNIA_INFER_GATEWAY_SECRET"
#: A JSON argv prefix a supervisor starts workers with instead of its own Python (test only).
COMMAND_ENV = "OMNIA_INFER_GATEWAY_COMMAND"
#: The exit code of a worker whose listener is lost.
LISTENER_LOST = 4


class GatewayCommand(Command):
    """Runs one gateway worker until it is drained, or its supervisor is gone."""

    name = "gateway"
    help = "run one gateway worker (serve starts these when [gateway] workers > 1)"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--worker-id", required=True, help="its id: gw-0, gw-1, ...")
        parser.add_argument("--channel", required=True, metavar="HOST:PORT",
                            help="the supervisor's gateway channel")
        parser.add_argument("--control", required=True,
                            help="the supervisor's control listener (route table, leases)")
        parser.add_argument("--admin", required=True,
                            help="where every request it does not serve is relayed")
        parser.add_argument("--listen-fd", type=int,
                            help="POSIX: the listening socket's inherited descriptor")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.core.home import HomeLayout, LoggingStore, resolve_home
        from omnia_infer.core.telemetry import LogSetup

        secret = os.environ.pop(SECRET_ENV, "")
        if not secret:
            return Failure(f"{SECRET_ENV} is not set: a gateway worker is started by serve "
                           "([gateway] workers)", code="gateway_secret",
                           exit_code=USAGE).report()
        home = HomeLayout(resolve_home(args.home))
        LogSetup.configure(LoggingStore(home.config_file).format(), process=args.worker_id)
        return GatewayWorkerProcess(worker_id=args.worker_id, channel=args.channel,
                                    control=args.control, admin=args.admin, home=home,
                                    secret=secret, listen_fd=args.listen_fd).run()

    @staticmethod
    def command_line(spec: "GatewayWorkerSpec", *, channel: str, control: str, admin: str,
                     home: Path, fd: Optional[int]) -> list[str]:
        """The argv ``serve`` starts ``spec``'s worker with: this Python's ``-m omnia_infer``,
        or the JSON argv prefix in ``OMNIA_INFER_GATEWAY_COMMAND``. No secret: that goes in
        the environment."""
        raw = os.environ.get(COMMAND_ENV, "")
        prefix = json.loads(raw) if raw else [sys.executable, "-m", "omnia_infer"]
        argv = [*prefix, "gateway", "--worker-id", spec.worker_id, "--channel", channel,
                "--control", control, "--admin", admin, "--home", str(home)]
        if fd is not None:
            argv += ["--listen-fd", str(fd)]
        return argv


class GatewayWorkerProcess:
    """One gateway worker, put together: what ``gateway`` runs, and what tests run in process."""

    #: How long it waits for its first route table.
    first_table_seconds = 5.0
    #: How long its last usage report may take as it goes.
    last_report_seconds = 5.0
    #: How long a drain waits, accepting nothing more, for connections already accepted to
    #: send their request (uvicorn's shutdown closes a connection that has sent none yet).
    settle_seconds = 5.0
    #: Windows: the requests (connections) a worker takes at once before it answers 503. Its
    #: selector loop watches at most 512 sockets: a request holds a client and an engine one,
    #: and the idle kept-alive and the links to the supervisor take the rest.
    windows_concurrency = 200

    def __init__(self, *, worker_id: str, channel: str, control: str, admin: str,
                 home: "HomeLayout", secret: str, listen_fd: Optional[int]) -> None:
        self.worker_id = worker_id
        self.channel_address = channel
        self.control = control
        self.admin = admin
        self.home = home
        self._secret = secret
        self.listen_fd = listen_fd
        #: An accept failed on the shared socket (asyncio closes it then): it exits 4.
        self.listener_lost = False
        self._server: Any = None
        self._settling: list[asyncio.Task] = []
        #: Told to drain: it closed its listener itself, so an accept failing now is expected.
        self._draining = False

    def run(self) -> int:
        """Until drained, or its supervisor is gone; the exit code. On Windows on the selector
        loop: the default proactor ties the shared socket to one process's completion port, so
        only one worker could accept on it (the others' first accept fails, "WinError 87"), and
        a worker killed with an overlapped accept pending broke the socket for the rest."""
        if sys.platform != "win32":
            return asyncio.run(self._run())
        loop = asyncio.SelectorEventLoop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(self._run())
        finally:
            loop.run_until_complete(loop.shutdown_asyncgens())
            asyncio.set_event_loop(None)
            loop.close()

    async def _run(self) -> int:
        import omnia_infer
        from omnia_infer.inference.serving.gateway.channel import AdmissionChannel
        from omnia_infer.inference.serving.gateway.links import WatchedRouteTable

        try:
            channel, welcome = await AdmissionChannel.connect(
                self.channel_address, worker_id=self.worker_id, secret=self._secret,
                version=omnia_infer.__version__)
        except PermissionError as exc:
            return Failure(f"gateway {self.worker_id}: {exc}", code="gateway_refused",
                           exit_code=USAGE).report()
        except OSError as exc:
            return Failure(f"gateway {self.worker_id}: the supervisor cannot be reached: {exc}",
                           code="gateway_unreachable").report()
        control = welcome.control_url or self.control
        routes = WatchedRouteTable(control, self._secret, reader_id=self.worker_id)
        watching = asyncio.ensure_future(routes.run())
        try:
            if not await routes.first(self.first_table_seconds):
                refused = isinstance(self._ended(watching), PermissionError)
                return Failure(f"gateway {self.worker_id}: no route table within "
                               f"{self.first_table_seconds:.0f}s",
                               code="gateway_refused" if refused else "gateway_no_table",
                               exit_code=USAGE if refused else 1).report()
            return await self._serve(channel, welcome, routes, watching, control)
        finally:
            watching.cancel()
            await channel.aclose()

    async def _serve(self, channel: Any, welcome: "Welcome", routes: "RouteTableSource",
                     watching: asyncio.Task, control: str) -> int:
        import uvicorn

        import omnia_infer
        from omnia_infer.core.home import QueueStore
        from omnia_infer.core.telemetry import MetricRegistry
        from omnia_infer.core.telemetry.merge import MetricFamilies
        from omnia_infer.inference.serving.gateway.forwarder import BrokeredForwarder
        from omnia_infer.inference.serving.gateway.links import LeasedQuotaSource
        from omnia_infer.inference.serving.gateway.relay import SupervisorRelay
        from omnia_infer.inference.serving.gateway.sender import ReplicaSender
        from omnia_infer.inference.serving.metrics import ServingMetrics
        from omnia_infer.inference.serving.quota import QuotaGate
        from omnia_infer.server.api.gateway_worker import GatewayWorkerApp, PathSplit
        from omnia_infer.server.api.policy import Lockout
        from omnia_infer.server.bootstrap.gateway.handoff import SharedListener
        from omnia_infer.server.services.gateway.resolver import TableResolver
        from omnia_infer.server.services.inference import InferenceService
        from omnia_infer.server.services.metrics import GatewayMetrics, GatewayProcessMetrics
        from omnia_infer.server.services.tenancy import TenantMetrics, TokenStore

        version = omnia_infer.__version__
        registry = MetricRegistry()
        process = GatewayProcessMetrics(registry, self.worker_id, supervisor=False)
        gateway = GatewayMetrics(registry, version, build_info=False)
        quota, leases, tenants, flushing = None, None, None, None
        if welcome.tenancy:
            leases = LeasedQuotaSource(control, self._secret)
            quota = QuotaGate(leases, gateway_id=self.worker_id)
            tenants = TenantMetrics(registry, quota)
            flushing = asyncio.ensure_future(quota.run())
        sender = ReplicaSender(verify=self._verify(welcome.nodes_ca))
        default_wait = QueueStore(self.home.config_file).load_wait_seconds()

        def load_wait(ref: "ModelRef") -> float:
            row = routes.routes(ref)
            return row.limits.load_wait_seconds if row is not None \
                and row.limits.load_wait_seconds else default_wait

        forwarder = BrokeredForwarder(channel, routes, sender, ServingMetrics(registry),
                                      load_wait_seconds=load_wait, on_admit=process.admitted)
        inference = InferenceService(forwarder, TableResolver(routes, channel), gateway,
                                     quota=quota, tenant_metrics=tenants)
        hot = GatewayWorkerApp(inference, TokenStore(self.home.tokens_file), Lockout(), gateway,
                               version=version, tenancy=welcome.tenancy,
                               tenant_metrics=tenants).build()
        relay = SupervisorRelay(welcome.admin_url or self.admin)
        channel.on_metrics(lambda: MetricFamilies.of(registry))
        listening = SharedListener.adopt(self.listen_fd, welcome.listen_share)
        server = uvicorn.Server(uvicorn.Config(
            PathSplit.of(hot, relay, process.took), lifespan="off", log_config=None,
            access_log=False, timeout_graceful_shutdown=None,
            limit_concurrency=self.concurrency_limit()))
        channel.on_drain(lambda: self._settling.append(asyncio.ensure_future(
            self._settle(server))))
        self._server = server
        asyncio.get_running_loop().set_exception_handler(self.loop_failed)
        serving = asyncio.ensure_future(server.serve(sockets=[listening]))
        waits = {serving, asyncio.ensure_future(channel.closed()), watching}
        if leases is not None:
            waits.add(asyncio.ensure_future(leases.refused.wait()))
        try:
            while not server.started and not serving.done():
                await asyncio.sleep(0.01)
            if server.started:
                channel.ready()
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            server.should_exit = True  # drained, the supervisor gone, or refused: finish
            await serving
            channel.bye(0)
            if self.listener_lost:
                return Failure(f"gateway {self.worker_id}: an accept failed on the shared "
                               "socket; it is bound again by the supervisor",
                               code="gateway_listener_lost", exit_code=LISTENER_LOST).report()
            ended = self._ended(watching)
            if isinstance(ended, PermissionError) or (leases is not None
                                                      and leases.refused.is_set()):
                return Failure(f"gateway {self.worker_id}: the supervisor refuses its route "
                               "table or leases", code="gateway_refused",
                               exit_code=USAGE).report()
            if ended is not None:
                return Failure(f"gateway {self.worker_id}: its route table failed: {ended}",
                               code="gateway_failed").report()
            return 0
        finally:
            for task in [*(waits - {serving, watching}), *self._settling]:
                task.cancel()
            if flushing is not None:
                flushing.cancel()
                with contextlib.suppress(BaseException):
                    await flushing
            with contextlib.suppress(Exception):
                listening.close()
            await relay.aclose()
            await sender.aclose()
            if quota is not None:
                await self._last_report(quota)
            if leases is not None:
                await leases.aclose()

    @classmethod
    def concurrency_limit(cls) -> Optional[int]:
        """uvicorn's ``limit_concurrency``: :attr:`windows_concurrency` on Windows (beyond it a
        request is answered 503 at once, never a crash of ``select``); no limit elsewhere."""
        return cls.windows_concurrency if sys.platform == "win32" else None

    async def _settle(self, server: Any) -> None:
        """Drained: accept nothing more at once, let the connections already accepted send
        their request (within :attr:`settle_seconds`), then stop: uvicorn finishes every
        request begun, and closes only connections idle between requests."""
        self._draining = True
        for listening in getattr(server, "servers", ()):  # none before uvicorn's startup
            listening.close()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.settle_seconds
        while self._unsaid(server) and loop.time() < deadline:
            await asyncio.sleep(0.01)
        server.should_exit = True

    @staticmethod
    def _unsaid(server: Any) -> bool:
        """Whether a connection is open that has not begun a request yet (uvicorn's HTTP
        protocols hold no ``cycle`` until their first request's headers are read)."""
        return any(getattr(connection, "cycle", True) is None
                   and getattr(connection, "transport", None) is not None
                   and not connection.transport.is_closing()
                   for connection in server.server_state.connections)

    def loop_failed(self, loop: asyncio.AbstractEventLoop, context: dict) -> None:
        """The loop's exception handler: an accept that failed on the shared socket (asyncio
        has closed this process's copy, so it takes no more connections) ends the worker with
        exit 4, after its requests; anything else as the loop's default handles it."""
        if str(context.get("message", "")).startswith("Accept failed on a socket"):
            if self._draining:  # it closed its own copy (Windows reports the pending accept)
                return
            if not self.listener_lost:
                _LOG.error("gateway %s: an accept failed on the shared socket (%s); finishing, "
                           "then exiting %d", self.worker_id, context.get("exception"),
                           LISTENER_LOST)
            self.listener_lost = True
            if self._server is not None:
                self._server.should_exit = True
            return
        loop.default_exception_handler(context)

    async def _last_report(self, quota: "QuotaGate") -> None:
        """What its last requests spent, reported before it goes (bounded): the periodic
        flush may not have run since, and the supervisor's usage book would miss it."""
        try:
            await asyncio.wait_for(quota.flush(), self.last_report_seconds)
        except Exception as exc:  # the ledger unreachable: its leases still bound the limits
            _LOG.warning("gateway %s: its last usage report failed; what it spent since the "
                         "last one is not booked: %s", self.worker_id, exc)

    @staticmethod
    def _ended(task: asyncio.Task) -> Optional[BaseException]:
        """What ended ``task``; None while it runs, or for a cancel."""
        if not task.done() or task.cancelled():
            return None
        return task.exception()

    @staticmethod
    def _verify(ca: str) -> Union[ssl.SSLContext, bool]:
        """What a node proxy's certificate is checked against: ``ca`` (PEM), else the
        system's."""
        return ssl.create_default_context(cadata=ca) if ca else True
