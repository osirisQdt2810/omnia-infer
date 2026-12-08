"""``omnia-infer serve``: run the gateway from this home's own selection (§2.9)."""

from __future__ import annotations

import argparse

from omnia_infer.server.bootstrap.commands.base import Command, Failure

#: The gateway's default port, unchanged since 0.3.
DEFAULT_PORT = 8721


class ServeCommand(Command):
    """Serves this home's current selection until told to stop."""

    name = "serve"
    help = "run the gateway"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, default=DEFAULT_PORT)
        parser.add_argument("--no-docs", action="store_true",
                            help="serve with /docs and /openapi.json turned off")
        parser.add_argument("--exit-with-stdin", action="store_true",
                            help="stop gracefully, models first, when stdin reaches its end")
        parser.add_argument("--models-dir",
                            help="the folder downloaded model weights live in (default: "
                                 "$OMNIA_INFER_MODELS_DIR, [paths] models, or <home>/models)")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.core.home import resolve_home
        from omnia_infer.server.bootstrap.container import Container
        from omnia_infer.server.bootstrap.runner import HOME_IN_USE, PORT_IN_USE, ServerRunner

        container = Container(resolve_home(args.home), public_docs=not args.no_docs,
                              models_dir=args.models_dir)
        runner = ServerRunner(container, host=args.host, port=args.port,
                              exit_with_stdin=args.exit_with_stdin)
        code = runner.run()
        if code == PORT_IN_USE:
            return Failure(f"port {args.port} on {args.host} is in use; nothing was started",
                           code="port_in_use", exit_code=code).report()
        if code == HOME_IN_USE:
            return Failure(f"{container.home.root} is already served by another gateway",
                           code="home_in_use", exit_code=code).report()
        return code
