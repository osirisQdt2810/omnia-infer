"""``omnia-infer``'s subcommands, one class each, in the order ``--help`` lists them.

    command.py           Command: the interface every subcommand implements
    token_command.py     TokenCommand: ``token issue|list|revoke|adopt``
    devices_command.py   DevicesCommand: ``devices``
    serve_command.py     ServeCommand: ``serve`` — run the gateway from this home's selection

``models``, ``engines``, ``selection``, ``init`` and ``openapi`` (``cli/commands/admin/``) are
not part of this PR: an operator reaches the same admin API ``serve`` now exposes over HTTP
(``/admin/models``, ``/admin/selection``, …) directly, and these thin CLI wrappers around it are
tracked as follow-up work, same as ``home/migration/``.
"""

from omnia_infer.cli.commands.command import Command
from omnia_infer.cli.commands.devices_command import DevicesCommand
from omnia_infer.cli.commands.serve_command import ServeCommand
from omnia_infer.cli.commands.token_command import TokenCommand

#: Every subcommand, in the order ``omnia-infer --help`` lists them.
COMMANDS: tuple[type[Command], ...] = (ServeCommand, TokenCommand, DevicesCommand)

__all__ = ["COMMANDS", "Command", "DevicesCommand", "ServeCommand", "TokenCommand"]
