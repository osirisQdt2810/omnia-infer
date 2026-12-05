"""``omnia-infer``'s subcommands, one class each, in the order ``--help`` lists them.

    command.py           Command: the interface every subcommand implements
    serve_command.py     ServeCommand: ``serve``
    token_command.py     TokenCommand: ``token issue|list|revoke|adopt``
    devices_command.py   DevicesCommand: ``devices``
    models_command.py    ModelsCommand: ``models`` and ``models fetch <id>``
    managed/             ``engines``, ``init`` and ``capabilities``, for a managed home
"""

from omnia_infer.cli.commands.command import Command
from omnia_infer.cli.commands.devices_command import DevicesCommand
from omnia_infer.cli.commands.managed import CapabilitiesCommand, EnginesCommand, InitCommand
from omnia_infer.cli.commands.models_command import ModelsCommand
from omnia_infer.cli.commands.serve_command import ServeCommand
from omnia_infer.cli.commands.token_command import TokenCommand

#: Every subcommand, in the order ``omnia-infer --help`` lists them.
COMMANDS: tuple[type[Command], ...] = (ServeCommand, TokenCommand, DevicesCommand, ModelsCommand,
                                       EnginesCommand, InitCommand, CapabilitiesCommand)

__all__ = ["COMMANDS", "CapabilitiesCommand", "Command", "DevicesCommand", "EnginesCommand",
           "InitCommand", "ModelsCommand", "ServeCommand", "TokenCommand"]
