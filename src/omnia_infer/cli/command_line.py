"""The ``omnia-infer`` command line: :class:`CommandLine` and :func:`main`."""

from __future__ import annotations

from typing import Optional, Sequence

from omnia_infer.cli.commands import COMMANDS, Command
from omnia_infer.cli.failure import Failure
from omnia_infer.cli.json_error_parser import JsonErrorParser
from omnia_infer.core.errors import ConfigError


class CommandLine:
    """Builds the parser from its commands, and runs the one asked for."""

    def __init__(self, commands: Optional[Sequence[Command]] = None) -> None:
        self.commands = list(commands) if commands is not None else [cls() for cls in COMMANDS]

    def parser(self) -> JsonErrorParser:
        parser = JsonErrorParser(
            prog="omnia-infer",
            description="Serve self-hosted models through one token-guarded gateway.")
        sub = parser.add_subparsers(dest="command", required=True, parser_class=JsonErrorParser)
        homed = Command.home_parent()
        for command in self.commands:
            child = sub.add_parser(command.name, parents=[homed] if command.homed else [],
                                   help=command.help)
            command.configure(child)
            child.set_defaults(handler=command)
        return parser

    def run(self, argv: Optional[list[str]] = None) -> int:
        """Parse ``argv`` and run its command; the exit code. A usage mistake exits (2) inside
        argparse; a failure a command lets out is reported (see :class:`Failure`), code 1."""
        args = self.parser().parse_args(argv)
        try:
            return args.handler.run(args)
        except (ConfigError, KeyError, ValueError, RuntimeError, OSError) as exc:
            return Failure.of(exc).report()


def main(argv: Optional[list[str]] = None) -> int:
    """``omnia-infer``: run the command ``argv`` names (the process's own when None)."""
    return CommandLine().run(argv)
