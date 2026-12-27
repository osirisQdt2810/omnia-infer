"""``EngineExtension``: our code inside an engine that others wrote, as far as the gateway knows it.

The engine runs without it. The code itself is ``extensions/omnia_ext/<name>/`` and is never
imported here: an engine names it, asks whether an environment has it, and starts through it.
"""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel


@dataclasses.dataclass(frozen=True)
class EngineExtension:
    #: Its folder under ``omnia_ext/``.
    name: str

    def installed(self, env: "EngineEnv") -> bool:
        """Whether ``env`` can import it: it travels in the copy of our own code that every
        engine's environment is pointed at (``WorkerPackage``)."""
        copy = env.our_code
        return copy is not None and (copy / "omnia_ext" / self.name / "__main__.py").is_file()

    def command(self, env: "EngineEnv", model: "ServedModel",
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
        return (str(env.python), "-m", f"omnia_ext.{self.name}", "--served-model-name", model.id,
                *chosen, "--", *server_args)
