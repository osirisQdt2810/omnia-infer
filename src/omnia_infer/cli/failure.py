"""How a command fails: said twice, for a person and for a program running it."""

from __future__ import annotations

import json
import sys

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

        Imported here, not at the top: ``--help`` should not load the install layer. The
        install-time failures (``services.failures``: ``DiskFullError``, ``FetchFailedError``)
        are added once ``install/`` exists (PR A step 3); until then their CLI commands raise
        plain ``RuntimeError``, caught below like any other.
        """
        from omnia_infer.core.errors import ConfigError
        from omnia_infer.devices import DeviceError

        return ((ConfigError, "config"), (DeviceError, "device"), (KeyError, "unknown_model"))
