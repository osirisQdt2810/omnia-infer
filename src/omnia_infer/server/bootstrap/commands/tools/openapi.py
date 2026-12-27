"""``omnia-infer openapi``: this gateway's OpenAPI contract, as one JSON document."""

from __future__ import annotations

import argparse
import json

from omnia_infer.server.bootstrap.commands.subcommand import Command


class OpenApiCommand(Command):
    """The schema every router builds against: fixed by the code, unchanged by what a home has
    picked or installed. ``omnia-infer openapi > docs/openapi.json`` is how the checked-in copy
    other repos read (Omnia's own client, remote operators) is kept in sync; ``test_openapi_
    snapshot.py`` fails the moment a route or a schema drifts from it."""

    name = "openapi"
    help = "print this gateway's OpenAPI contract as JSON"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        pass

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.core.home import resolve_home
        from omnia_infer.server.api.app import ApiApp
        from omnia_infer.server.bootstrap.container import Container

        app = ApiApp(Container(resolve_home(args.home))).build()
        print(json.dumps(app.openapi(), indent=2, sort_keys=True))
        return 0
