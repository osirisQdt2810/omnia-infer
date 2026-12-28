"""``KvRun``: one run of a replica that publishes KV events. ``EngineKvEvents``: where a
replica's engine publishes them, in which format, and
where it renders and tokenises a prompt (§6.5's ``kv_events`` capability, D25, D26). Plain
data, so a launch that carries it can cross the agent protocol (D10), as ``EngineGauges``
does.

The endpoint is a loopback TCP address. vLLM binds an endpoint only when it holds a wildcard;
on a plain address its publisher connects, so the agent listens there and the engine dials it
(and dials again whenever the agent's listener comes back).
"""

from __future__ import annotations

import dataclasses
import urllib.parse
from typing import Optional


@dataclasses.dataclass(frozen=True)
class EngineKvEvents:
    #: ``tcp://127.0.0.1:<port>``; "": the engine publishes no KV events.
    endpoint: str = ""
    #: The reader of its batches (``vllm``): a key of ``BATCH_FORMATS``.
    format: str = ""
    #: The topic its messages carry; "" for every message.
    topic: str = ""
    #: Where it renders and tokenises a prompt (``/tokenize``); "": the router cannot ask it.
    tokenize_path: str = ""

    @property
    def port(self) -> Optional[int]:
        """The endpoint's TCP port; None without one."""
        if not self.endpoint.startswith("tcp://"):
            return None
        try:
            return urllib.parse.urlsplit(self.endpoint).port
        except ValueError:
            return None

    @property
    def host(self) -> str:
        """The endpoint's host ("" without one)."""
        if not self.endpoint.startswith("tcp://"):
            return ""
        try:
            return urllib.parse.urlsplit(self.endpoint).hostname or ""
        except ValueError:
            return ""


@dataclasses.dataclass(frozen=True)
class KvRun:
    """One run of one replica whose engine publishes KV events."""

    replica_id: str
    generation: int
    model: str
    source: EngineKvEvents

    @property
    def key(self) -> str:
        return f"{self.replica_id}/{self.generation}"
