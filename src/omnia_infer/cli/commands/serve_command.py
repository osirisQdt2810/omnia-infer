"""``omnia-infer serve``: run the gateway."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading

from omnia_infer.cli.commands.command import Command
from omnia_infer.cli.config_source import ConfigSource
from omnia_infer.cli.failure import Failure
from omnia_infer.config import AppConfig, ConfigError, resolve_home

#: ``serve``'s exit code when something already listens on its port.
PORT_IN_USE = 3


class ServeCommand(Command):
    """Serves a config, or with ``--mode`` the managed home's own, until told to stop."""

    name = "serve"
    help = "run the gateway"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("-c", "--config")
        parser.add_argument("--host")
        parser.add_argument("--port", type=int)
        parser.add_argument("--mode", choices=("cpu", "gpu"),
                            help="serve the managed home's config, which must be for this mode")
        parser.add_argument("--exit-with-stdin", action="store_true",
                            help="stop gracefully, models first, when stdin reaches its end")

    def run(self, args: argparse.Namespace) -> int:
        import uvicorn

        from omnia_infer.engines.process import LoopbackPort
        from omnia_infer.server.app import create_app

        config = self._config(args)
        host, port = args.host or config.server.host, args.port or config.server.port
        if not LoopbackPort(port, host).is_free():
            return Failure(f"port {port} on {host} is in use; nothing was started",
                           code="port_in_use", exit_code=PORT_IN_USE).report()
        server = uvicorn.Server(uvicorn.Config(create_app(config), host=host, port=port,
                                               log_level="info"))
        if args.exit_with_stdin:
            self._exit_when_stdin_closes(server)
        # Closing the terminal sends SIGHUP, whose default is to die on the spot, without the
        # lifespan shutdown: the models, each in a session of its own, would go on holding their
        # devices. Taken as uvicorn takes SIGTERM, it is a graceful exit that stops them first.
        previous = self._on_hangup(server.handle_exit)
        try:
            server.run()
        finally:
            if previous is not None:
                self._on_hangup(previous)
        return 0

    @staticmethod
    def _config(args: argparse.Namespace) -> AppConfig:
        """The config to serve: with ``--mode``, the managed home's own, which must be for that
        mode (``init`` sets a home up for one mode at a time)."""
        home = resolve_home(args.home)
        if not args.mode:
            return ConfigSource(home).load(args.config)
        from omnia_infer.managed import ManagedHome

        managed = ManagedHome(home)
        if args.config:
            raise ConfigError("--mode serves the home's own config.toml: leave out -c")
        if not managed.managed:
            raise ConfigError(f"{managed.config_file} does not exist: run "
                              f"`omnia-infer init --home H --mode {args.mode}` first")
        if managed.mode() != args.mode:
            raise ConfigError(f"this home is set up for {managed.mode() or 'no'} mode, not "
                              f"{args.mode}: run `omnia-infer init --mode {args.mode}` first")
        return AppConfig.load(managed.config_file, home=home)

    @staticmethod
    def _on_hangup(handler) -> object:
        """Take SIGHUP as ``handler`` takes it, where there is one; the previous handler, or None.

        Windows has no SIGHUP: closing a console window ends its programs another way.
        """
        if not hasattr(signal, "SIGHUP"):
            return None
        return signal.signal(signal.SIGHUP, handler)

    @staticmethod
    def _exit_when_stdin_closes(server) -> None:
        """Stop ``server`` gracefully, its models first, once stdin reaches its end.

        How a parent that may die without a word (killed from a task manager) ends the gateway:
        its end of the pipe closes with it, whatever killed it. Without a stdin at all, that is
        now.
        """
        def watch() -> None:
            try:
                fd = sys.stdin.fileno() if sys.stdin is not None else -1
                while fd >= 0 and os.read(fd, 4096):
                    pass
            except (OSError, ValueError):
                pass
            server.should_exit = True

        threading.Thread(target=watch, name="exit-with-stdin", daemon=True).start()
