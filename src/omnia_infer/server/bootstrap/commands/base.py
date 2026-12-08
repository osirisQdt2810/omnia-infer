"""One ``omnia-infer`` subcommand, and how a command fails.

    Command   the ABC every subcommand implements: name, help, configure(), run()
    Failure   an error said on stderr and as a JSON line, with its code and exit code
    USAGE     ``main``'s exit code for a usage mistake, as argparse's own
"""

from __future__ import annotations

import abc
import argparse
import json
import sys
from typing import ClassVar

#: ``main``'s exit code for a usage mistake, as argparse's own.
USAGE = 2


class Failure:
    """A failure, reported both ways: an English reason on stderr (``omnia-infer: ...``), and
    one JSON line on stdout, ``{"event": "error", "code": "...", "message": "..."}``."""

    def __init__(self, message: str, *, code: str = "failed", exit_code: int = 1) -> None:
        self.message = message
        self.code = code
        self.exit_code = exit_code

    @classmethod
    def of(cls, exc: BaseException) -> Failure:
        """The failure an exception a command let out stands for."""
        return cls(cls.message_of(exc), code=cls.code_of(exc))

    @classmethod
    def usage(cls, message: str) -> Failure:
        """A usage mistake argparse could not catch itself."""
        return cls(message, code="usage", exit_code=USAGE)

    def report(self) -> int:
        """Say it both ways; the exit code to return."""
        print(json.dumps({"event": "error", "code": self.code, "message": self.message}),
              flush=True)
        print(f"omnia-infer: {self.message}", file=sys.stderr, flush=True)
        return self.exit_code

    @staticmethod
    def code_of(exc: BaseException) -> str:
        """The error code for an exception: the first entry of the table it is an instance of."""
        for types, code in Failure._codes():
            if isinstance(exc, types):
                return code
        return "failed"

    @staticmethod
    def message_of(exc: BaseException) -> str:
        """An exception's message: a KeyError's own words, not their repr; the type when
        empty."""
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
        return str(message) or type(exc).__name__

    @staticmethod
    def _codes() -> tuple[tuple[type[BaseException] | tuple[type[BaseException], ...], str], ...]:
        """Exception types and their codes, most specific first.

        Imported here, not at the top: ``--help`` should not load the layers below. Any other
        failure a command lets out (a ``RuntimeError``, an ``OSError``) is ``failed``.
        """
        from omnia_infer.core.errors import ConfigError
        from omnia_infer.devices import DeviceError

        return ((ConfigError, "config"), (DeviceError, "device"), (KeyError, "unknown_model"))


class Command(abc.ABC):
    """A subcommand: its name and help, the arguments it takes, and what it does.

    Add one: subclass, declare ``name`` and ``help``, add its arguments in :meth:`configure`,
    and list it in ``omnia_infer.server.bootstrap.commands.COMMANDS`` where it should show in ``--help``.
    """

    name: ClassVar[str]
    help: ClassVar[str]
    #: Whether it takes ``--home`` (every command so far).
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

    @staticmethod
    def models_dir_parent() -> argparse.ArgumentParser:
        """``--models-dir``, as a parent parser: every command that reads or fetches weights
        (``serve``, ``models``, ``selection``) takes it, so the CLI and the gateway look in
        the same folder (``ModelsDirResolver``)."""
        parent = argparse.ArgumentParser(add_help=False)
        Command.add_models_dir(parent)
        return parent

    @staticmethod
    def add_models_dir(parser: argparse.ArgumentParser) -> None:
        """Add ``--models-dir`` to ``parser`` itself (a command with no action of its own)."""
        parser.add_argument("--models-dir",
                            help="the folder downloaded model weights live in (default: "
                                 "$OMNIA_INFER_MODELS_DIR, [paths] models, or <home>/models)")

    @abc.abstractmethod
    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Add this command's own arguments to its subparser."""

    @abc.abstractmethod
    def run(self, args: argparse.Namespace) -> int:
        """Do it; the exit code. A failure may also be raised (see ``CommandLine.run``)."""
