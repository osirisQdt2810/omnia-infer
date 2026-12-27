"""What an engine is given when a model starts.

    ServedModel   the model: what it was asked to be, and what it may take
    EngineEnv     the engine's own environment: a venv (its interpreter, scripts and site-packages,
                  §2.6, D3), or an unpacked release archive and the program it holds

What it answers, a :class:`~omnia_infer.core.contracts.engine.launch.WorkerLaunch`, may go to
another machine; these two stay on this one. A hand-config ``[[models]]`` entry is read as
:class:`~omnia_infer.core.home.ModelSpec` (§2.9); an installed catalog model becomes a
``ServedModel`` in the coordinator's ``WorkerPoolFactory`` the first time a request names it. It
carries no engine name (D6): which engine runs it is the catalog's ``BackendResolver``'s decision.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any, Mapping, Optional


@dataclasses.dataclass(frozen=True)
class ServedModel:
    #: What clients send as ``model``.
    id: str
    #: ``text`` | ``stt`` | ``tts`` | ``embeddings`` | ``image``.
    kind: str
    #: ``cpu`` | ``gpu``.
    mode: str
    #: Device memory it needs in this mode (0 on the CPU): from the resolved variant's ``fit``.
    required_mib: int = 0
    #: A text model's context size (llama.cpp's ``-c``); 0 for a kind that has none.
    ctx_size: int = 0
    #: Requests a text model serves at once (llama.cpp's ``-np``); 0 leaves it to the engine.
    parallel: int = 0
    #: How its KV cache is stored (``f16``, ``q8_0``, ``q4_0``); "" for the engine's default.
    kv_cache_type: str = ""
    #: The most replicas of it that run at once (``[replicas]``).
    max_replicas: int = 1
    #: Extra server arguments the resolved variant always runs with.
    server_args: tuple[str, ...] = ()
    #: ``[models.options]``-shaped overrides, read by the resolved engine's own ``Options``.
    options: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    #: Ops from ``kernels/`` the resolved variant turns on (D41), through the engine's own
    #: extension, and their options (its ``additional_config``); never on the agent wire: the
    #: launch argv already says both (D14).
    extensions: tuple[str, ...] = ()
    additional_config: Mapping[str, Any] = dataclasses.field(default_factory=dict)


#: The file in an environment's site-packages that names the copy of our own code it imports from.
OUR_CODE_PTH = "omnia_infer_worker.pth"


@dataclasses.dataclass(frozen=True)
class EngineEnv:
    #: ``<home>/engines/<engine>/env/``.
    root: Path
    #: ``<home>/models/`` — weights live here, shared across every engine env.
    model_cache: Path
    #: Extra folders a launched worker loads libraries from (a GPU runtime's, §2.4).
    library_dirs: tuple[str, ...] = ()
    #: The engine's own server program: under ``root`` where an archive build keeps it (its plan's
    #: ``BinaryRequirement.binary_path``), or the whole path of an operator's; "" for a venv.
    binary_path: str = ""

    @property
    def python(self) -> Path:
        return self.bin_path("python")

    def bin_path(self, name: str) -> Path:
        folder = "Scripts" if os.name == "nt" else "bin"
        suffix = ".exe" if os.name == "nt" else ""
        return self.root / folder / f"{name}{suffix}"

    @property
    def binary(self) -> Optional[Path]:
        """The program :attr:`binary_path` names; None for an env with none (a venv)."""
        return self.root / self.binary_path if self.binary_path else None

    @property
    def site_dir(self) -> Path:
        if os.name == "nt":
            return self.root / "Lib" / "site-packages"
        matches = sorted((self.root / "lib").glob("python3.*/site-packages"))
        return matches[0] if matches else self.root / "lib" / "site-packages"

    @property
    def our_code(self) -> Optional[Path]:
        """The copy of our own code this environment imports from (:data:`OUR_CODE_PTH` names it);
        None for one never pointed at a copy."""
        pth = self.site_dir / OUR_CODE_PTH
        return Path(pth.read_text(encoding="utf-8").strip()) if pth.is_file() else None

    @property
    def installed(self) -> bool:
        return self.python.is_file()

    def hub(self, *, offline: bool) -> dict[str, str]:
        """For an engine whose package can fetch from the Hugging Face hub by itself: where it
        keeps what it fetches; ``offline``, for a model whose files are here: nothing is ever
        asked for, a file that is missing is an error."""
        return {"HF_HUB_CACHE": str(self.model_cache / "huggingface" / "hub"),
                **({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"} if offline else {})}
