"""``omnia-infer``'s subcommands, one class each, in the order ``--help`` lists them.

    base.py      Command, Failure, USAGE: the interface every subcommand implements, and how
                 one fails
    serve.py     ServeCommand: ``serve`` — run the gateway over this home's installed models
    tokens.py    TokenCommand: ``token issue|list|revoke|adopt``
    devices.py   DevicesCommand: ``devices``
    openapi.py   OpenApiCommand: ``openapi`` — this gateway's OpenAPI contract as JSON
    bench.py     BenchCommand: ``bench`` — TTFT, TPOT, throughput and goodput of an endpoint
    admin/       InitCommand, ModelsCommand, EnginesCommand (D7): the
                 operator's own, over the services, not over HTTP

Each command imports the Container, the API and the services inside ``run()`` only, so
``--help`` stays cheap.
"""

from omnia_infer.server.bootstrap.commands.admin import (
    EnginesCommand,
    InitCommand,
    ModelsCommand,
)
from omnia_infer.server.bootstrap.commands.base import USAGE, Command, Failure
from omnia_infer.server.bootstrap.commands.bench import BenchCommand
from omnia_infer.server.bootstrap.commands.devices import DevicesCommand
from omnia_infer.server.bootstrap.commands.openapi import OpenApiCommand
from omnia_infer.server.bootstrap.commands.serve import ServeCommand
from omnia_infer.server.bootstrap.commands.tokens import TokenCommand

#: Every subcommand, in the order ``omnia-infer --help`` lists them.
COMMANDS: tuple[type[Command], ...] = (ServeCommand, InitCommand, ModelsCommand, EnginesCommand,
                                      OpenApiCommand, TokenCommand, DevicesCommand, BenchCommand)

__all__ = ["COMMANDS", "USAGE", "BenchCommand", "Command", "DevicesCommand", "EnginesCommand",
           "Failure", "InitCommand", "ModelsCommand", "OpenApiCommand", "ServeCommand",
           "TokenCommand"]
