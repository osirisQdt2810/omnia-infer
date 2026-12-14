"""The mlx engine's launcher (D41; D14: the launch argv shows the extension, its optimisations
and their options):

    python -m omnia_ext_mlx [--served-model-name ID] [--ops qmv4[,...]]
                            [--additional-config JSON] -- <mlx_lm.server arguments>

``--ops`` lists the kernels ops the model may run (its catalog variant's ``extensions``) and
``--additional-config`` the optimisations it uses with their options (its
``additional_config``, one table per optimisation id, resolved through ``REGISTRY``; an op no
table names runs its own binding). An op nobody declares, or one this extension has no plug
point for, stops the start before anything serves; an unknown id or key is warned about and
ignored. Then, when this machine passes the system checks, each optimisation is applied (the
version-guarded loader patch); otherwise the model serves stock. ``--served-model-name``
makes requests for that name (the gateway's catalog id) load the server's own ``--model``.
Then ``mlx_lm.server.main()`` runs with the arguments after ``--``.

    ExtServer  ``run()``
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any, Callable, Optional, Sequence

from omnia_kernels.core.extension import EngineContext, Extension
from omnia_kernels.core.extension_registry import ExtensionRegistry
from omnia_kernels.core.registry import KernelConfigError, OpRegistry

from omnia_ext_mlx.patch.names import ServedName
from omnia_ext_mlx.runtime.registry import discovered
from omnia_ext_mlx.system.checks import SystemChecks

_LOG = logging.getLogger("omnia_ext_mlx")


class ExtServer:
    def __init__(self, argv: Sequence[str], *, registry: Optional[OpRegistry] = None,
                 checks: Optional[SystemChecks] = None,
                 extensions: Optional[ExtensionRegistry] = None,
                 names: Optional[ServedName] = None,
                 stock: Optional[Callable[[Sequence[str]], None]] = None) -> None:
        """Raises:
        KernelConfigError: ``--additional-config`` is not a JSON object."""
        argv = list(argv)
        split = argv.index("--") if "--" in argv else len(argv)
        parser = argparse.ArgumentParser(prog="python -m omnia_ext_mlx")
        parser.add_argument("--ops", default="", help="the kernels ops, comma-separated")
        parser.add_argument("--additional-config", default="{}",
                            help="the optimisations and their options, one JSON table each")
        parser.add_argument("--served-model-name", default="",
                            help="the name requests ask for the model by")
        args = parser.parse_args(argv[:split])
        self._ops = tuple(filter(None, (part.strip() for part in args.ops.split(","))))
        self._config = self._parsed(args.additional_config)
        self._served_name = args.served_model_name
        self._stock_args = argv[split + 1:]
        self._registry = registry
        self._checks = checks or SystemChecks()
        self._extensions = extensions
        self._names = names or ServedName()
        self._stock = stock or self._mlx_lm_server

    @staticmethod
    def _parsed(text: str) -> dict[str, Any]:
        try:
            config = json.loads(text)
        except ValueError as exc:
            raise KernelConfigError(f"--additional-config is not JSON: {exc}") from None
        if not isinstance(config, dict):
            raise KernelConfigError(f"--additional-config is a JSON object, not {config!r}")
        return config

    def run(self) -> None:
        """Raises:
        KernelConfigError: an op nobody declares, or one with no plug point here."""
        self._log_to_stderr()
        registry = self._registry or OpRegistry.default()
        for name in self._ops:
            registry.op(name)
        extensions = self._extensions or discovered()
        optimisations = extensions.resolve(self._ops, self._config) if self._ops else []
        if self._served_name:
            self._names.apply(self._served_name)
        if optimisations:
            self._apply(registry, optimisations)
        self._stock(self._stock_args)

    def _apply(self, registry: OpRegistry, optimisations: Sequence[Extension]) -> None:
        report = self._checks.run()
        if not report.ok:
            _LOG.warning("extensions off, serving stock: %s", report.reason)
            return
        ctx = EngineContext("mlx", registry, report.device)
        for optimisation in optimisations:
            optimisation.apply(ctx, self._config)

    @staticmethod
    def _mlx_lm_server(args: Sequence[str]) -> None:
        from mlx_lm import server

        sys.argv = ["mlx_lm.server", *args]
        server.main()

    @staticmethod
    def _log_to_stderr() -> None:
        """Our own loggers to stderr (the worker log), leaving mlx-lm's own setup alone (and
        not propagated to the root handler it adds, which would print each line twice)."""
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
        for name in ("omnia_ext_mlx", "omnia_kernels"):
            logger = logging.getLogger(name)
            if not logger.handlers:
                logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            logger.propagate = False
