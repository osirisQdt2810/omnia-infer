"""``omnia-infer``'s subcommands, one class each, in the order ``--help`` lists them.

    command.py           Command: the interface every subcommand implements
    token_command.py     TokenCommand: ``token issue|list|revoke|adopt``
    devices_command.py   DevicesCommand: ``devices``

``serve``, ``models``, ``engines``, ``selection``, ``init`` and ``openapi`` land on the new
``api``/``services``/``install``/``home`` layers later in this PR (§6 steps 3-6, ``cli/commands/
admin/``); 0.5's ``serve``/``models``/``managed/`` commands were removed in the same commit that
removed ``server/``/``managed/`` (both depended on the Engine/ProcessEngine shape §2.2 replaces).
"""

from omnia_infer.cli.commands.command import Command
from omnia_infer.cli.commands.devices_command import DevicesCommand
from omnia_infer.cli.commands.token_command import TokenCommand

#: Every subcommand, in the order ``omnia-infer --help`` lists them.
COMMANDS: tuple[type[Command], ...] = (TokenCommand, DevicesCommand)

__all__ = ["COMMANDS", "Command", "DevicesCommand", "TokenCommand"]
