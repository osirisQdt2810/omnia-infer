"""What an engine answers when a model is to start (``Engine.launch``), here or on another machine.

    WorkerLaunch  what to run for one replica — an engine's whole answer to ``launch()``; its
                  ``shown_argv()`` masks the secrets an operator may pass, and its ``gauges``
                  say where it publishes its load, its ``kv_events`` its KV events;
                  ``portable()``/``placed()`` carry it to another machine
    HostPaths     one machine's home and weights folders, and the tokens that stand for them
                  in a launch sent to another machine
"""

from __future__ import annotations

import dataclasses
import re
from typing import ClassVar, Mapping, Optional

from omnia_infer.core.contracts.engine.gauges import EngineGauges
from omnia_infer.core.contracts.kv.source import EngineKvEvents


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
    #: Where this replica publishes its load (its engine's ``gauges``; ``ReplicaPoolFactory``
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
