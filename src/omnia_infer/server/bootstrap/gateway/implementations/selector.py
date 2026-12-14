"""``GatewayWorkerSelector``: which gateway worker a multi-process gateway runs, decided in one
place, once, as the server is built (1.1, D44):

1. ``OMNIA_INFER_GATEWAY_COMMAND`` (a JSON argv prefix; the contract suites' only):
   ``CommandGatewayWorker``;
2. else the implementation named by ``OMNIA_INFER_GATEWAY_WORKER``, which wins over the home's
   ``[gateway] worker`` (``"python"`` by default): ``GoGatewayWorker`` for ``"go"``, prepared
   here (fetched and verified);
3. else, and whenever the native worker cannot be had, ``PythonGatewayWorker``, with one
   warning saying why.

Holds: ``GatewayWorkerSelector``.
"""

from __future__ import annotations

import json
import logging
import os
from typing import TYPE_CHECKING, Callable, ClassVar, Optional

from omnia_infer import envs
from omnia_infer.core.errors import ConfigError
from omnia_infer.server.bootstrap.commands.node.gateway import COMMAND_ENV
from omnia_infer.server.bootstrap.gateway.implementations.base import GatewayWorker
from omnia_infer.server.bootstrap.gateway.implementations.go import GoGatewayWorker
from omnia_infer.server.bootstrap.gateway.implementations.python import (
    CommandGatewayWorker,
    PythonGatewayWorker,
)

if TYPE_CHECKING:
    from omnia_infer.core.home import GatewaySettings, HomeLayout

_LOG = logging.getLogger(__name__)


class GatewayWorkerSelector:
    """Chooses the gateway worker implementation for one home and version."""

    #: A JSON argv prefix the workers start with instead (test only).
    COMMAND_ENV: ClassVar[str] = COMMAND_ENV

    def __init__(self, home: "HomeLayout", version: str, *,
                 go: Optional[Callable[[], GoGatewayWorker]] = None) -> None:
        """``go``: builds the native worker (this home's and version's when None)."""
        self.home = home
        self.version = version
        self._go = go or (lambda: GoGatewayWorker(home, version))

    @staticmethod
    def choice(settings: "GatewaySettings") -> str:
        """The implementation asked for: ``OMNIA_INFER_GATEWAY_WORKER``, else ``[gateway]
        worker``."""
        return envs.OMNIA_INFER_GATEWAY_WORKER or settings.worker

    def select(self, settings: "GatewaySettings") -> GatewayWorker:
        """The gateway worker to run, prepared.

        Raises:
            ConfigError: ``OMNIA_INFER_GATEWAY_COMMAND`` is not a JSON list of strings.
        """
        raw = os.environ.get(self.COMMAND_ENV, "")
        if raw:
            return CommandGatewayWorker(self._command(raw))
        if self.choice(settings) == GoGatewayWorker.implementation:
            worker = self._go()
            try:
                worker.prepare()
                return worker
            except ConfigError as exc:
                _LOG.warning('the gateway worker "go": %s; the Python gateway workers serve '
                             "instead", exc)
        return PythonGatewayWorker()

    def _command(self, raw: str) -> list[str]:
        try:
            prefix = json.loads(raw)
        except ValueError:
            prefix = None
        if not (isinstance(prefix, list) and prefix
                and all(isinstance(part, str) for part in prefix)):
            raise ConfigError(f"{self.COMMAND_ENV} must be a JSON list of strings, not {raw!r}")
        return prefix
