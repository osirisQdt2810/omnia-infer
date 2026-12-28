"""The operator's tools around a gateway, each a subcommand of its own.

    bench/    Measures how fast a server answers.
    deps/     Keeps every outside version in one list.
    devices/  The `devices` command.
    openapi/  The `openapi` command.
    tokens/   The `token` command.
"""

from omnia_infer.bootstrap.commands.tools.bench.command import BenchCommand
from omnia_infer.bootstrap.commands.tools.deps.command import DepsCommand
from omnia_infer.bootstrap.commands.tools.devices.command import DevicesCommand
from omnia_infer.bootstrap.commands.tools.openapi.command import OpenApiCommand
from omnia_infer.bootstrap.commands.tools.tokens.command import TokenCommand

__all__ = ["BenchCommand", "DepsCommand", "DevicesCommand", "OpenApiCommand", "TokenCommand"]
