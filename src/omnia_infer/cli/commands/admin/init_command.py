"""``omnia-infer init``: create (or re-initialise) a home, over the services ``serve`` uses."""

from __future__ import annotations

import argparse

from omnia_infer.cli.commands.command import Command


class InitCommand(Command):
    """Creates this home's own ``config.toml``/state, migrating an existing 0.3-0.5 one first.

    An operator's own ``llama-server`` (``--llamacpp-binary``) waives llama.cpp's own
    environment for every mode it can serve (D7); the Rollout's own qdt-server step.
    """

    name = "init"
    help = "create (or re-initialise) a home"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--llamacpp-binary",
                            help="a llama-server of the operator's own, run instead of a "
                                 "managed build")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.bootstrap import Container
        from omnia_infer.config import resolve_home

        container = Container(resolve_home(args.home))
        migrated = container.migrate()
        if args.llamacpp_binary:
            container.devices_store.set_operator_binary("llamacpp", args.llamacpp_binary)
        if migrated:
            print(f"migrated an existing home at {container.home.root} "
                  "(its old config.toml is kept as config.toml.v05.bak)")
        else:
            print(f"home ready at {container.home.root}")
        return 0
