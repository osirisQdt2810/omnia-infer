"""One ``omnia-infer`` subcommand: :class:`Command`."""

from __future__ import annotations

import abc
import argparse
from typing import ClassVar


class Command(abc.ABC):
    """A subcommand: its name and help, the arguments it takes, and what it does.

    Add one: subclass, declare ``name`` and ``help``, add its arguments in :meth:`configure`,
    and list it in ``omnia_infer.cli.commands.COMMANDS`` where it should show in ``--help``.
    """

    name: ClassVar[str]
    help: ClassVar[str]
    #: Whether it takes ``--home`` (every command but ``devices``).
    homed: ClassVar[bool] = True

    @staticmethod
    def home_parent() -> argparse.ArgumentParser:
        """``--home``, as a parent parser: ``CommandLine`` attaches it to every homed command's
        own subparser; a command whose OWN action is a nested subparser (``models``,
        ``selection``) attaches it again to each action, so ``--home`` is accepted either side
        of the action name (argparse does not look past it otherwise)."""
        parent = argparse.ArgumentParser(add_help=False)
        parent.add_argument("--home", help="the folder state, logs and downloads live under "
                                           "(default: $OMNIA_INFER_HOME, or this checkout)")
        return parent

    @abc.abstractmethod
    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Add this command's own arguments to its subparser."""

    @abc.abstractmethod
    def run(self, args: argparse.Namespace) -> int:
        """Do it; the exit code. A failure may also be raised (see ``CommandLine.run``)."""
