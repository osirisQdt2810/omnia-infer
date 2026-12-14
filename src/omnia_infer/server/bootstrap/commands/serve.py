"""``omnia-infer serve``: run the gateway over this home (§2.9): every model installed there is
served, loaded when a request first names it. ``--agents per-gpu`` runs the models through an
agent process per GPU and one for the CPU (§5.5 phase 2); ``--gpus`` names the GPUs it uses.
``--agents none`` runs no agent of this machine's own: only other machines' agents, which join
through ``[nodes]`` (phase 3). ``--workers N`` (else ``[gateway] workers``, 1) runs N gateway
worker processes on the public socket, this one their supervisor (0.18, D27-D30); it warns
when N is above the CPU count less one, and when ``[gateway] worker = "go"`` (1.1) has no worker
to replace (one process). With ``[tenants]`` it warns once when a model's
saturation detector is set to ``enforce``: the detector sheds load whatever the tenant (D23)."""

from __future__ import annotations

import argparse
import logging
import os

from omnia_infer.server.bootstrap.commands.base import Command, Failure

_LOG = logging.getLogger(__name__)

#: The gateway's default port, unchanged since 0.3.
DEFAULT_PORT = 8721


class ServeCommand(Command):
    """Serves this home's installed models until told to stop."""

    name = "serve"
    help = "run the gateway"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, default=DEFAULT_PORT)
        parser.add_argument("--no-docs", action="store_true",
                            help="serve with /docs and /openapi.json turned off")
        parser.add_argument("--exit-with-stdin", action="store_true",
                            help="stop gracefully, models first, when stdin reaches its end")
        parser.add_argument("--agents", choices=("local", "per-gpu", "none"), default="local",
                            help="local: one process (the default); per-gpu: an agent process "
                                 "per GPU and one for the CPU, each running its own models; "
                                 "none: only other machines' agents ([nodes] listen)")
        parser.add_argument("--gpus", type=self._indices, metavar="I[,J...]",
                            help="only these GPU indices (default: every one)")
        parser.add_argument("--workers", type=int, metavar="N",
                            help="gateway worker processes on the public socket, 1 to 32 "
                                 "(default: [gateway] workers, else 1: this one process)")
        self.add_models_dir(parser)

    @staticmethod
    def _indices(raw: str) -> tuple[int, ...]:
        """``0,2`` as ``(0, 2)``."""
        try:
            indices = tuple(int(part) for part in raw.split(","))
        except ValueError:
            raise argparse.ArgumentTypeError(f"{raw!r} is not a list of GPU indices") from None
        if not indices or min(indices) < 0:
            raise argparse.ArgumentTypeError(f"{raw!r} is not a list of GPU indices")
        return indices

    @staticmethod
    def warn_if_enforced(config_file) -> bool:
        """Warn (once) when tenancy meets a ``saturation = "enforce"`` anywhere in
        ``[routing]``: the detector refuses requests whatever their tenant. Whether it warned."""
        from omnia_infer.core.errors import ConfigError
        from omnia_infer.core.home import RoutingStore

        store = RoutingStore(config_file)
        try:
            enforced = any(store.settings(model_id).saturation == "enforce"
                           for model_id in ("", *store.model_ids()))
        except ConfigError:
            return False  # serve's own check refuses it, with its own message
        if enforced:
            _LOG.warning("[tenants] is on and [routing] saturation = \"enforce\": the "
                         "saturation detector refuses requests whatever their tenant (it is "
                         "tenant-blind); \"shadow\" keeps fair admission in charge")
        return enforced

    @staticmethod
    def workers(flag, config_file) -> int:
        """``--workers``, else ``[gateway] workers``; a warning above the CPU count less one,
        and one for a native worker (``[gateway] worker = "go"``) with nothing to replace.

        Raises:
            ConfigError: it is not a whole number from 1 to 32, or ``[gateway]`` is malformed.
        """
        from omnia_infer.core.home import GatewayStore
        from omnia_infer.server.bootstrap.gateway.implementations import GatewayWorkerSelector

        settings = GatewayStore(config_file).settings()
        workers = (GatewayStore.workers(flag, "--workers") if flag is not None
                   else settings.workers)
        cpus = os.cpu_count() or 1
        if workers > 1 and workers > cpus - 1:
            _LOG.warning("%d gateway workers on %d CPUs: leave one for the supervisor (at most "
                         "%d)", workers, cpus, max(1, cpus - 1))
        if GatewayWorkerSelector.choice(settings) == "go" and workers == 1:
            _LOG.warning('the gateway worker "go" ([gateway] worker or OMNIA_INFER_GATEWAY_WORKER) '
                         "is the worker of a multi-process gateway; with one gateway process "
                         "there is none, and this process serves on its own (set [gateway] "
                         "workers above 1 to use it)")
        return workers

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.core.errors import ConfigError
        from omnia_infer.core.home import HomeLayout, NodesStore, resolve_home
        from omnia_infer.server.bootstrap.container import Container
        from omnia_infer.server.bootstrap.runner import HOME_IN_USE, PORT_IN_USE, ServerRunner

        home = resolve_home(args.home)
        if args.agents == "local" and NodesStore(HomeLayout(home).config_file).settings():
            raise ConfigError("remote nodes ([nodes] listen) need --agents per-gpu or none")
        workers = self.workers(getattr(args, "workers", None), HomeLayout(home).config_file)
        container = Container(home, public_docs=not args.no_docs,
                              models_dir=args.models_dir, agents=args.agents, gpus=args.gpus,
                              workers=workers)
        if container.tenancy:
            self.warn_if_enforced(container.home.config_file)
        runner = ServerRunner(container, host=args.host, port=args.port,
                              exit_with_stdin=args.exit_with_stdin)
        code = runner.run()
        if code == PORT_IN_USE:
            return Failure(f"{runner.busy} is in use; nothing was started",
                           code="port_in_use", exit_code=code).report()
        if code == HOME_IN_USE:
            return Failure(f"{container.home.root} is already served by another gateway",
                           code="home_in_use", exit_code=code).report()
        return code
