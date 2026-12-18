"""``omnia-infer`` — run the gateway, manage tokens, and inspect what this machine can run.

    omnia-infer serve   [--host H] [--port P] [--exit-with-stdin] [--no-docs]
    omnia-infer init    [--llamacpp-binary PATH]
    omnia-infer models | engines | openapi   (over the services ``serve`` uses)
    omnia-infer token   issue <name> [--admin] | list | revoke <name> | adopt <name> --stdin
    omnia-infer devices [--probe auto|nvidia|rocm|apple|cpu|vulkan]
    omnia-infer bench   --model ID [--url U] [--mode cpu|gpu] [--concurrency N]
                        [--requests N | --duration S] [--slo-ttft-ms MS] [--slo-tpot-ms MS] ...

    JsonErrorParser   argparse, whose usage mistakes are also a JSON ``error`` line
    CommandLine       the parser built from the commands, and running the one asked for
    main()            the installed command's entry point

Every command but ``devices`` and ``bench`` takes ``--home H`` (or ``OMNIA_INFER_HOME``): the
folder relative paths, tokens, logs and downloads live under. Without one, a checkout is its own
home.

A failure says why twice: an English reason on stderr (``omnia-infer: ...``), and one JSON line
on stdout, ``{"event": "error", "code": "...", "message": "..."}``. Exit codes: 0 done; 1 refused
or failed; 2 a usage mistake. The commands themselves live in ``server/bootstrap/commands/``.
"""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence

from omnia_infer.core.errors import ConfigError
from omnia_infer.server.bootstrap.commands import COMMANDS, Command
from omnia_infer.server.bootstrap.commands.subcommand import Failure


class JsonErrorParser(argparse.ArgumentParser):
    """An ArgumentParser that prints ``{"event": "error", "code": "usage", ...}`` on stdout
    before argparse's own usage message and exit code 2."""

    def error(self, message: str):  # type: ignore[override]
        print(json.dumps({"event": "error", "code": "usage", "message": message}), flush=True)
        super().error(message)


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
