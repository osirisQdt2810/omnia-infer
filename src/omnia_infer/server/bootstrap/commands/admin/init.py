"""``omnia-infer init``: create (or re-initialise) a home, over the services ``serve`` uses."""

from __future__ import annotations

import argparse

from omnia_infer.server.bootstrap.commands.admin.home_write import WriteLock
from omnia_infer.server.bootstrap.commands.subcommand import Command, Failure


class InitCommand(Command):
    """Creates this home's own folders and state.

    An operator's own ``llama-server`` (``--llamacpp-binary``) waives llama.cpp's own
    environment for every mode it can serve (D7); the Rollout's own server step.
    """

    name = "init"
    help = "create (or re-initialise) a home"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--llamacpp-binary",
                            help="a llama-server of the operator's own, run instead of a "
                                 "managed build")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.core.home import HomeInUse, resolve_home
        from omnia_infer.server.bootstrap.container import Container

        container = Container(resolve_home(args.home))
        try:
            with WriteLock(container.home.gateway_lock_file).held():
                if args.llamacpp_binary:
                    container.devices_store.set_operator_binary("llamacpp",
                                                                 args.llamacpp_binary)
        except HomeInUse as exc:
            return Failure(str(exc), code="home_in_use").report()
        print(f"home ready at {container.home.root}")
        return 0
