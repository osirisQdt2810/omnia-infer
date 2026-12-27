"""The launch contract between an engine and the serving layer.

    ServedModel   one model this gateway serves, as the catalog and the serving layer see it
    EngineEnv     one engine's own env: a venv (its interpreter, scripts and site-packages,
                  §2.6, D3), or an unpacked release archive and the binary it holds
    WorkerLaunch  what to run for one replica — an engine's whole answer to ``launch()``; its
                  ``shown_argv()`` masks the secrets an operator may pass, and its ``gauges``
                  say where it publishes its load, its ``kv_events`` its KV events;
                  ``portable()``/``placed()`` carry it to another machine
    HostPaths     one machine's home and weights folders, and the tokens that stand for them
                  in a launch sent to another machine
    InsufficientMemory  ``launch()``'s refusal: the chosen device lacks the memory the model
                  needs, so nothing is started

A hand-config ``[[models]]`` entry is read as :class:`~omnia_infer.core.home.ModelSpec` (§2.9);
an installed catalog model (prepared + fetched) is turned into a ``ServedModel`` by the
services' ``WorkerPoolFactory`` the first time a request names it. ``ServedModel`` carries no
engine name (D6): which engine runs it is the catalog's ``BackendResolver``'s decision.
"""

from __future__ import annotations

import dataclasses
import os
import re
from pathlib import Path
from typing import Any, ClassVar, Mapping, Optional

from omnia_infer.core.contracts.engine.gauges import EngineGauges
from omnia_infer.core.contracts.kv.source import EngineKvEvents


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


@dataclasses.dataclass(frozen=True)
class HostPaths:
    """One machine's home and weights folders. A launch built on one machine names its paths;
    sent to another, they become :attr:`TOKENS` (:meth:`WorkerLaunch.portable`), and that machine
    puts its own back (:meth:`WorkerLaunch.placed`)."""

    home: str
    models: str

    #: What stands for :attr:`home` and :attr:`models` in a launch between machines.
    TOKENS: ClassVar[tuple[str, str]] = ("${OMNIA_HOME}", "${OMNIA_MODELS}")

    def neutral(self, text: str) -> str:
        """``text`` with each of this machine's folders, where it appears as a whole path (or the
        head of one), replaced by its token: the longest first, so a weights folder inside the
        home is its own token."""
        folders = {_trimmed(folder): token for folder, token in zip(
            (self.home, self.models), self.TOKENS, strict=True) if folder}
        if not folders:
            return text
        heads = "|".join(re.escape(f) for f in sorted(folders, key=len, reverse=True))
        # Ends where a path does: a separator, the end, or what lists or quotes paths (":",
        # ";", ",", a quote); never mid-name, nor before a space ("/srv/omnia old" is not ours).
        pattern = rf"(?<![\w.\-/\\])(?:{heads})(?=$|[/\\:;,'\"])"
        return re.sub(pattern, lambda match: folders[match.group(0)], text)

    def resolved(self, text: str) -> str:
        """``text`` with every token replaced by this machine's own folder."""
        for token, folder in zip(self.TOKENS, (self.home, self.models), strict=True):
            text = text.replace(token, _trimmed(folder))
        return text


def _trimmed(folder: str) -> str:
    """``folder`` without a trailing separator (a root stays as it is)."""
    stripped = folder.rstrip("/\\")
    return stripped or folder


@dataclasses.dataclass(frozen=True)
class WorkerLaunch:
    argv: tuple[str, ...]
    env: Mapping[str, str] = dataclasses.field(default_factory=dict)
    health_path: str = "/health"
    ready_timeout_seconds: float = 900.0
    #: Folders of runtime libraries the launched process loads that are not beside it (Windows'
    #: CUDA runtime, ``LibraryPath``).
    library_dirs: tuple[str, ...] = ()
    #: Device memory this replica holds once up, when the engine knows better than the model's
    #: declared need (vLLM preallocates its share of the card); 0: the declared need.
    device_mib: int = 0
    #: Where this replica publishes its load (its engine's ``gauges``; ``WorkerPoolFactory``
    #: stamps it): what the node agent scrapes.
    gauges: EngineGauges = EngineGauges()
    #: Where this replica publishes its KV events and tokenises a prompt (vLLM with several
    #: replicas, D25); None: it publishes none, and the router stays approximate for it.
    kv_events: Optional[EngineKvEvents] = None
    #: System RAM this replica's engine takes beyond its process's own (a CPU tier of its KV
    #: cache); an agent refuses the launch when its host has less free. 0: none.
    host_mib: int = 0

    #: Flags whose value is a secret: never shown (``/admin/status``).
    SECRET_FLAGS: ClassVar[frozenset[str]] = frozenset({"--api-key", "--hf-token", "-hft",
                                                        "--token"})

    def shown_argv(self) -> tuple[str, ...]:
        """:attr:`argv` as it may be shown: the value after a :attr:`SECRET_FLAGS` flag, and
        the value of its ``--flag=value`` form, become ``***``; nothing else changes. A secret
        flag in a masked place (two in a row) is masked too, and so is the value after it."""
        shown: list[str] = []
        masked = False
        for arg in self.argv:
            flag, equals, _value = arg.partition("=")
            if masked:
                shown.append("***")
                masked = arg in self.SECRET_FLAGS
            elif arg in self.SECRET_FLAGS:
                shown.append(arg)
                masked = True
            elif equals and flag in self.SECRET_FLAGS:
                shown.append(f"{flag}=***")
            else:
                shown.append(arg)
        return tuple(shown)

    def portable(self, paths: HostPaths) -> WorkerLaunch:
        """This launch as another machine can run it: ``paths`` (this machine's folders) in its
        argv, its env values and its library folders become :attr:`HostPaths.TOKENS`."""
        return self._mapped(paths.neutral)

    def placed(self, paths: HostPaths) -> WorkerLaunch:
        """This launch on the machine ``paths`` names: every token becomes its folder there.
        Idempotent: a launch with no token is unchanged."""
        return self._mapped(paths.resolved)

    def _mapped(self, rewrite) -> WorkerLaunch:
        return dataclasses.replace(
            self, argv=tuple(rewrite(arg) for arg in self.argv),
            env={key: rewrite(value) for key, value in self.env.items()},
            library_dirs=tuple(rewrite(folder) for folder in self.library_dirs))


class InsufficientMemory(RuntimeError):
    """``launch()`` refuses: the chosen device has less free memory than the model needs, so
    starting the engine would only fail inside it; or the engine started and ran out of GPU
    memory before it was ready (the serving layer's ``Worker`` reads that from its log). Either
    way the client gets ``gpu_unavailable`` (``reason_code``: ``insufficient_memory``)."""

    reason_code = "insufficient_memory"
