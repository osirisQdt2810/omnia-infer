"""The gateway workers that need no native binary: omnia-infer's own, and the one a test names.

``PythonGatewayWorker`` is ``omnia-infer gateway`` run by this very interpreter (0.18): the
default, and what every other implementation falls back to when it cannot be had.
``CommandGatewayWorker`` is whatever ``OMNIA_INFER_GATEWAY_COMMAND`` names (a JSON argv prefix):
the contract suites' way to run any implementation, never read by a user's server
configuration (it is how the Go worker, or any other written from ``PROCESS.md``, is held to
the same suites as this one, D16). Neither has anything to prepare: both start as they are.

Holds: ``PythonGatewayWorker``, ``CommandGatewayWorker``.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import ClassVar

from omnia_infer.server.bootstrap.gateway.implementations.base import GatewayWorker


class PythonGatewayWorker(GatewayWorker):
    """omnia-infer's own gateway worker, in this Python."""

    implementation: ClassVar[str] = "python"

    def executable(self) -> list[str]:
        return [sys.executable, "-m", "omnia_infer"]


class CommandGatewayWorker(GatewayWorker):
    """The worker a test command names (any implementation)."""

    implementation: ClassVar[str] = "command"

    def __init__(self, prefix: Sequence[str]) -> None:
        self.prefix = list(prefix)

    def executable(self) -> list[str]:
        return list(self.prefix)
