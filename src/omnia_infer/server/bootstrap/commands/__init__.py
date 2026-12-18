"""``omnia-infer``'s subcommands, one class each, in the order ``--help`` lists them.

    subcommand.py  Command, Failure, USAGE: the interface every subcommand implements, and how
                   one fails
    admin/         InitCommand, ModelsCommand, EnginesCommand (D7): the operator's own, over
                   the services, not over HTTP
    node/          ServeCommand, AgentCommand, GatewayCommand, FakeEngineCommand: ``serve`` and
                   the processes that run under it, ``agent``, ``gateway`` and ``fake-engine``
    tools/         TokenCommand, DevicesCommand, OpenApiCommand, BenchCommand, DepsCommand:
                   ``token``, ``devices``, ``openapi``, ``bench`` and ``deps``, the operator's
                   tools around a gateway

The package holds only the interface and the registry (``COMMANDS``); every command lives in a
family package beside it. Each command imports the Container, the API and the services inside
``run()`` only, so ``--help`` stays cheap.
"""

from omnia_infer.server.bootstrap.commands.admin import (
    EnginesCommand,
    InitCommand,
    ModelsCommand,
)
from omnia_infer.server.bootstrap.commands.node import (
    AgentCommand,
    FakeEngineCommand,
    GatewayCommand,
    ServeCommand,
)
from omnia_infer.server.bootstrap.commands.subcommand import USAGE, Command, Failure
from omnia_infer.server.bootstrap.commands.tools import (
    BenchCommand,
    DepsCommand,
    DevicesCommand,
    OpenApiCommand,
    TokenCommand,
)

#: Every subcommand, in the order ``omnia-infer --help`` lists them.
COMMANDS: tuple[type[Command], ...] = (ServeCommand, InitCommand, ModelsCommand, EnginesCommand,
                                      OpenApiCommand, TokenCommand, DevicesCommand, BenchCommand,
                                      DepsCommand, AgentCommand, GatewayCommand,
                                      FakeEngineCommand)

__all__ = ["COMMANDS", "USAGE", "AgentCommand", "BenchCommand", "Command", "DepsCommand",
           "DevicesCommand", "EnginesCommand", "FakeEngineCommand", "Failure", "GatewayCommand",
           "InitCommand", "ModelsCommand", "OpenApiCommand", "ServeCommand", "TokenCommand"]
