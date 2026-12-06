"""``omnia-infer``'s subcommands, one class each, in the order ``--help`` lists them.

    command.py           Command: the interface every subcommand implements
    token_command.py     TokenCommand: ``token issue|list|revoke|adopt``
    devices_command.py   DevicesCommand: ``devices``
    serve_command.py     ServeCommand: ``serve`` — run the gateway from this home's selection
    openapi_command.py   OpenApiCommand: ``openapi`` — this gateway's OpenAPI contract as JSON
    admin/               InitCommand, ModelsCommand, EnginesCommand, SelectionCommand (D7):
                         the operator's own, over the services, not over HTTP
"""

from omnia_infer.cli.commands.admin import (
    EnginesCommand,
    InitCommand,
    ModelsCommand,
    SelectionCommand,
)
from omnia_infer.cli.commands.command import Command
from omnia_infer.cli.commands.devices_command import DevicesCommand
from omnia_infer.cli.commands.openapi_command import OpenApiCommand
from omnia_infer.cli.commands.serve_command import ServeCommand
from omnia_infer.cli.commands.token_command import TokenCommand

#: Every subcommand, in the order ``omnia-infer --help`` lists them.
COMMANDS: tuple[type[Command], ...] = (ServeCommand, InitCommand, ModelsCommand, EnginesCommand,
                                      SelectionCommand, OpenApiCommand, TokenCommand,
                                      DevicesCommand)

__all__ = ["COMMANDS", "Command", "DevicesCommand", "EnginesCommand", "InitCommand",
           "ModelsCommand", "OpenApiCommand", "SelectionCommand", "ServeCommand",
           "TokenCommand"]
