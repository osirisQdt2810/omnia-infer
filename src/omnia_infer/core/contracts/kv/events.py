"""The KV events v1 (``omnia.kv.v1``, D25): an engine's prefix-cache events, keyed by omnia's
own block keys (:class:`~omnia_infer.core.contracts.kv.keys.BlockKeys`), as an agent relays
them to the coordinator. ``contracts/omnia/kv/v1/kv.proto`` is the source of truth; these
dataclasses mirror it by hand and :data:`KV_WIRE` writes them as proto3 JSON (D10). A key is 16
hex digits (proto3 JSON has no portable 64-bit integer).

Holds: ``Medium``, ``BlocksStored``, ``BlocksRemoved``, ``AllCleared``, ``KvEvent``,
``ReplicaKvEvents``, ``KvEventBatch``, ``KvAck``, ``KvPaths`` and :data:`KV_WIRE`.
"""

from __future__ import annotations

import dataclasses
import enum
from typing import ClassVar, Optional

from omnia_infer.core.contracts.wire import ProtoJson, WireSchema


class Medium(enum.Enum):
    """Where an engine holds a block: its GPU memory, or a slower tier."""

    UNSPECIFIED = 0
    GPU = 1
    CPU = 2
    DISK = 3


@dataclasses.dataclass(frozen=True)
class BlocksStored:
    """Blocks now held in ``medium``."""

    keys: tuple[str, ...] = ()
    medium: Medium = Medium.UNSPECIFIED


@dataclasses.dataclass(frozen=True)
class BlocksRemoved:
    """Blocks no longer held in ``medium``."""

    keys: tuple[str, ...] = ()
    medium: Medium = Medium.UNSPECIFIED


@dataclasses.dataclass(frozen=True)
class AllCleared:
    """The run holds no block any more (its cache was reset, or it slept)."""


@dataclasses.dataclass(frozen=True)
class KvEvent:
    """One event: exactly one member is set (a oneof); none is a kind this reader does not
    know, which it skips."""

    stored: Optional[BlocksStored] = None
    removed: Optional[BlocksRemoved] = None
    cleared: Optional[AllCleared] = None


@dataclasses.dataclass(frozen=True)
class ReplicaKvEvents:
    """One run's events since its last batch, in order. ``reset``: what the reader held of the
    run is dropped first (the stream began, reconnected, or lost a message)."""

    replica_id: str = ""
    generation: int = 0
    model: str = ""
    block_tokens: int = 0
    reset: bool = False
    #: Blocks the agent could not key (an unknown parent, a LoRA block, a partial block).
    dropped: int = 0
    events: tuple[KvEvent, ...] = ()

    @property
    def key(self) -> str:
        """The run, as the router remembers it: ``<replica id>/<generation>``."""
        return f"{self.replica_id}/{self.generation}"


@dataclasses.dataclass(frozen=True)
class KvEventBatch:
    """What an agent relays at once: its runs' events, under its registration's epoch."""

    agent_id: str = ""
    epoch: int = 0
    replicas: tuple[ReplicaKvEvents, ...] = ()


@dataclasses.dataclass(frozen=True)
class KvAck:
    """The coordinator's answer: ``reregister`` when it no longer knows the epoch, so every
    stream starts again with a reset."""

    reregister: bool = False


class KvPaths:
    """Where the events are posted: ``/<package>.<service>/<method>``."""

    SERVICE: ClassVar[str] = "omnia.kv.v1.KvEvents"
    PUBLISH: ClassVar[str] = f"/{SERVICE}/Publish"


#: How ``kv.v1``'s values are written.
KV_WIRE = ProtoJson(WireSchema(
    messages={"BlocksStored": BlocksStored, "BlocksRemoved": BlocksRemoved,
              "AllCleared": AllCleared, "KvEvent": KvEvent,
              "ReplicaKvEvents": ReplicaKvEvents, "KvEventBatch": KvEventBatch,
              "KvAck": KvAck},
    enums={Medium: "MEDIUM_"},
    oneofs={KvEvent: {"body": ("stored", "removed", "cleared")}},
))
