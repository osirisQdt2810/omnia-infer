"""The operator's tools around a gateway, each a subcommand of its own.

    tokens.py   TokenCommand: ``token issue|list|revoke|adopt``
    devices.py  DevicesCommand: ``devices``
    openapi.py  OpenApiCommand: ``openapi``, this gateway's OpenAPI contract as JSON
    bench/      Measures how fast a server answers.
    deps/       Keeps every outside version in one list.
"""

from omnia_infer.bootstrap.commands.tools.bench.command import BenchCommand
from omnia_infer.bootstrap.commands.tools.deps.command import DepsCommand
from omnia_infer.bootstrap.commands.tools.devices.command import DevicesCommand
from omnia_infer.bootstrap.commands.tools.openapi.command import OpenApiCommand
from omnia_infer.bootstrap.commands.tools.tokens.command import TokenCommand

__all__ = ["BenchCommand", "DepsCommand", "DevicesCommand", "OpenApiCommand", "TokenCommand"]
