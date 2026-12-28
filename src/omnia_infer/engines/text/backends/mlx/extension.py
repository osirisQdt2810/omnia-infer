"""``MlxExtension``: our code inside MLX's own server, as far as the gateway knows it.

The server runs without it. The code itself is ``extensions/omnia_ext/mlx/`` and is never imported
here: the engine asks whether an environment has it, and starts through it.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from omnia_infer.engines.launch import EngineEnv, ServedModel


class MlxExtension:
    @staticmethod
    def installed(env: "EngineEnv") -> bool:
        """Whether ``env`` can import it: it travels in the copy of our own code that every
        engine's environment is pointed at (``WorkerPackage``)."""
        copy = env.our_code
        return copy is not None and (copy / "omnia_ext" / "mlx" / "__main__.py").is_file()

    @staticmethod
    def command(env: "EngineEnv", model: "ServedModel",
                server_args: Sequence[str]) -> tuple[str, ...]:
        """The engine's own server started through it: the name the model answers to, the ops it
        may run and their options, then the server's arguments as they are. The command line says
        all it does (D14)."""
        chosen: tuple[str, ...] = ()
        if model.extensions:
            chosen = ("--ops", ",".join(model.extensions))
            if model.additional_config:
                chosen += ("--additional-config", json.dumps(
                    model.additional_config, sort_keys=True, separators=(",", ":")))
        return (str(env.python), "-m", "omnia_ext.mlx", "--served-model-name", model.id,
                *chosen, "--", *server_args)
