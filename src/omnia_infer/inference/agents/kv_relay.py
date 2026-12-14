"""The agent's KV event relay (§6.6, D12, D25): it hears each ready replica's engine publish its
prefix-cache events, keys every stored block with omnia's own chained key over its token ids,
and relays the keys as ``omnia.kv.v1`` batches, so the coordinator never learns an engine's
hashes or formats.

Holds: ``KvRun`` (one run whose engine publishes KV events), ``KvKeyer`` (one run's engine
hashes -> omnia keys), ``KvStream`` (one run's subscription: messages in order, a gap or a new
connection read as a reset) and ``KvRelay`` (every run followed, batches flushed to a sink).

Everything runs on the event loop (C1): one message is read, decoded and keyed at a time, and
a batch is flushed every :attr:`KvRelay.flush_seconds` or sooner once it holds
:attr:`KvRelay.max_events` events.
"""

from __future__ import annotations

import array
import asyncio
import collections
import contextlib
import dataclasses
import logging
from typing import Awaitable, Callable, ClassVar, Hashable, Iterable, Optional, Sequence

from omnia_infer.core.native import NativeKv
from omnia_infer.core.wire import WireError
from omnia_infer.inference.engines.kv import (
    BATCH_FORMATS,
    KV_WIRE,
    AllCleared,
    BlockKeys,
    BlocksRemoved,
    BlocksStored,
    ClearedBlocks,
    EngineKvEvents,
    KvAck,
    KvEvent,
    KvEventBatch,
    Medium,
    RemovedBlocks,
    ReplicaKvEvents,
    StoredBlocks,
    ZmtpError,
    ZmtpSubscriber,
)
from omnia_infer.inference.engines.kv.batches import EngineEvent

_LOG = logging.getLogger(__name__)
#: An engine's medium name -> the kv.v1 medium; any other reads as unspecified.
_MEDIA = {"gpu": Medium.GPU, "cpu": Medium.CPU, "disk": Medium.DISK}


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


def _ids(tokens: Sequence[int]) -> Sequence[int]:
    """``tokens`` as an ``array('I')`` the native keyer reads in one copy; as they are when one
    is not a uint32 (it then reads them one by one, the chain ending at that block)."""
    try:
        return array.array("I", tokens)
    except (OverflowError, TypeError):
        return tokens


class KvKeyer:
    """One run's map from its engine's block hashes to omnia keys, oldest first, capped at
    :attr:`capacity` (FIFO). A removal does not prune it, so a later chain still finds its
    parent. The map lives in ``omnia_infer_kv``'s ``EngineKeyer`` when that is installed (D43),
    keying and dropping exactly as this class's own code, the oracle."""

    capacity: ClassVar[int] = 131_072
    #: At most this many keys in one relayed event (a longer store is split).
    keys_per_event: ClassVar[int] = 16_384

    def __init__(self, model: str) -> None:
        self.model = model
        self._keys: collections.OrderedDict[Hashable, int] = collections.OrderedDict()
        self._seeds: dict[int, int] = {}
        native = NativeKv.load()
        self._native = None if native is None else native.EngineKeyer(
            BlockKeys.model_bytes(model), self.capacity)

    def __len__(self) -> int:
        return len(self._native) if self._native is not None else len(self._keys)

    def key(self, events: Sequence[EngineEvent]) -> tuple[list[KvEvent], int, int]:
        """``(kv.v1 events, blocks dropped, block size seen)`` for one batch of the engine's
        events, in order. A stored block is dropped (counted) when its parent is not known,
        it belongs to a LoRA adapter, its tokens are not whole blocks, or a token id is not a
        uint32 (that block and the ones after it); a removal of a hash never keyed is
        ignored."""
        out: list[KvEvent] = []
        dropped = block_tokens = 0
        for event in events:
            if isinstance(event, StoredBlocks):
                keys, lost = self._stored(event)
                dropped += lost
                if keys:
                    block_tokens = event.block_tokens
                    out.extend(KvEvent(stored=BlocksStored(part, _MEDIA.get(
                        event.medium, Medium.UNSPECIFIED))) for part in self._parts(keys))
            elif isinstance(event, RemovedBlocks):
                keys = self._removed(event.engine_hashes)
                out.extend(KvEvent(removed=BlocksRemoved(part, _MEDIA.get(
                    event.medium, Medium.UNSPECIFIED))) for part in self._parts(keys))
            elif isinstance(event, ClearedBlocks):
                out.append(KvEvent(cleared=AllCleared()))
        return out, dropped, block_tokens

    def _stored(self, event: StoredBlocks) -> tuple[list[str], int]:
        count, size = len(event.engine_hashes), event.block_tokens
        if event.lora or size <= 0 or len(event.tokens) != count * size:
            return [], count
        if self._native is not None:
            return self._native.stored(event.engine_hashes, event.parent, _ids(event.tokens),
                                       size) if count else ([], 0)
        if event.parent is None:
            parent: Optional[int] = self._seeds.get(size)
            if parent is None:
                parent = self._seeds[size] = BlockKeys.seed(self.model, size)
        else:
            parent = self._keys.get(event.parent)
        if parent is None:
            return [], count
        keys: list[str] = []
        for index, engine_hash in enumerate(event.engine_hashes):
            try:
                parent = BlockKeys.chain(parent, event.tokens[index * size:(index + 1) * size])
            except ValueError:
                return keys, count - index
            self._remember(engine_hash, parent)
            keys.append(BlockKeys.hex(parent))
        return keys, 0

    def _removed(self, engine_hashes: Sequence[Hashable]) -> list[str]:
        if self._native is not None:
            return self._native.removed(engine_hashes)
        return [BlockKeys.hex(self._keys[h]) for h in engine_hashes if h in self._keys]

    def _remember(self, engine_hash: Hashable, key: int) -> None:
        self._keys[engine_hash] = key
        self._keys.move_to_end(engine_hash)
        while len(self._keys) > self.capacity:
            self._keys.popitem(last=False)

    def _parts(self, keys: list[str]) -> Iterable[tuple[str, ...]]:
        for start in range(0, len(keys), self.keys_per_event):
            yield tuple(keys[start:start + self.keys_per_event])


class KvStream:
    """One run's subscription: each message ``[topic, sequence (8 bytes, big-endian),
    payload]`` read, decoded and keyed, and handed on as one :class:`ReplicaKvEvents`. The
    first message, the first after its publisher reconnected or after a sequence gap, and the
    first after a message that could not be read, all carry ``reset``."""

    #: The pause before listening again on an address that could not be bound.
    retry_seconds: ClassVar[float] = 1.0

    def __init__(self, run: KvRun) -> None:
        self.run_of = run
        self.keyer = KvKeyer(run.model)
        self._reader = BATCH_FORMATS[run.source.format]()
        self._sequence: Optional[int] = None
        self._reset = True
        self.block_tokens = 0
        self.subscriber: Optional[ZmtpSubscriber] = None

    def restart(self) -> None:
        """The next message carries ``reset`` (what the coordinator held of it was lost)."""
        self._reset = True

    async def run(self, out: Callable[[ReplicaKvEvents], None]) -> None:
        """Until cancelled: listen on the run's endpoint, then hand on every message."""
        source = self.run_of.source
        warned = False
        while self.subscriber is None:
            try:
                self.subscriber = await ZmtpSubscriber.listen(
                    source.host, source.port or 0, source.topic.encode("utf-8"))
            except OSError as exc:
                if not warned:
                    _LOG.warning("[%s] cannot hear its KV events on %s: %s",
                                 self.run_of.replica_id, source.endpoint, exc)
                    warned = True
                await asyncio.sleep(self.retry_seconds)
        try:
            while True:
                try:
                    frames = await self.subscriber.receive()
                except ZmtpError as exc:
                    _LOG.info("[%s] KV events: %s", self.run_of.replica_id, exc)
                    self._lost()
                    continue
                events = self.read(frames)
                if events is not None:
                    out(events)
        finally:
            await self.subscriber.aclose()

    def read(self, frames: Sequence[bytes]) -> Optional[ReplicaKvEvents]:
        """One message, keyed; None (and a reset next) for one that cannot be read."""
        if len(frames) < 3 or len(frames[1]) != 8:
            self._lost()
            return None
        sequence = int.from_bytes(frames[1], "big")
        gap = self._sequence is not None and sequence != self._sequence + 1
        self._sequence = sequence
        try:
            raw = self._reader.read(frames[2])
        except ValueError as exc:
            _LOG.info("[%s] an unreadable KV event batch: %s", self.run_of.replica_id, exc)
            self._lost()
            return None
        events, dropped, size = self.keyer.key(raw)
        self.block_tokens = size or self.block_tokens
        reset, self._reset = self._reset or gap, False
        run = self.run_of
        return ReplicaKvEvents(run.replica_id, run.generation, run.model, self.block_tokens,
                               reset, dropped, tuple(events))

    def _lost(self) -> None:
        self._sequence = None
        self._reset = True


class KvRelay:
    """Follows every run ``runs()`` lists (a new one subscribed, a gone one ended), and flushes
    what they published to ``sink`` as one :class:`KvEventBatch` (more when over a bound)."""

    flush_seconds: ClassVar[float] = 0.1
    max_events: ClassVar[int] = 4096
    max_body_bytes: ClassVar[int] = 1 << 20
    #: Events held while the sink is slow, beyond which they are dropped and every stream
    #: resets (the coordinator rebuilds from the next events).
    max_pending: ClassVar[int] = 16 * 4096

    def __init__(self, runs: Callable[[], Iterable[KvRun]],
                 sink: Callable[[KvEventBatch], Awaitable[KvAck]], *, agent_id: str = "local",
                 epoch: Callable[[], int] = lambda: 0) -> None:
        self._runs = runs
        self._sink = sink
        self.agent_id = agent_id
        self._epoch = epoch
        self._streams: dict[str, tuple[KvStream, asyncio.Task]] = {}
        self._pending: list[ReplicaKvEvents] = []
        self._held = 0
        self._full = asyncio.Event()

    @property
    def streams(self) -> dict[str, KvStream]:
        """The runs followed now, by key."""
        return {key: stream for key, (stream, _task) in self._streams.items()}

    async def run(self) -> None:
        """Until cancelled: follow the runs, flush, wait a tick."""
        try:
            while True:
                self.follow()
                await self.flush()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._full.wait(), self.flush_seconds)
        finally:
            await self.aclose()

    def follow(self) -> None:
        """Subscribe to each run listed and not followed yet; end each followed and not
        listed (its pending events go with it)."""
        listed = {run.key: run for run in self._runs()
                  if run.source.endpoint and run.source.format in BATCH_FORMATS}
        for key in [k for k in self._streams if k not in listed]:
            _stream, task = self._streams.pop(key)
            task.cancel()
            self._pending = [p for p in self._pending if p.key != key]
        for key, run in listed.items():
            if key not in self._streams:
                stream = KvStream(run)
                self._streams[key] = (stream, asyncio.ensure_future(stream.run(self._take)))

    def _take(self, events: ReplicaKvEvents) -> None:
        """One run's message: merged into what it has pending (a reset replaces it)."""
        if events.reset:
            self._pending = [p for p in self._pending if p.key != events.key]
        at = next((i for i, p in enumerate(self._pending) if p.key == events.key), None)
        if at is None:
            self._pending.append(events)
        else:
            last = self._pending[at]
            self._pending[at] = dataclasses.replace(
                last, block_tokens=events.block_tokens, dropped=last.dropped + events.dropped,
                events=last.events + events.events)
        self._held = sum(len(p.events) for p in self._pending)
        if self._held > self.max_pending:
            _LOG.warning("KV events: %d held unsent; dropped, every stream starts again",
                         self._held)
            self._pending.clear()
            self._held = 0
            self._restart_all()
        elif self._held >= self.max_events:
            self._full.set()

    def _restart_all(self) -> None:
        for stream, _task in self._streams.values():
            stream.restart()

    def batches(self, pending: Sequence[ReplicaKvEvents]) -> list[KvEventBatch]:
        """``pending`` as batches of at most :attr:`max_events` events and about
        :attr:`max_body_bytes` each: a run's events split across batches keep their order,
        and only its first part carries ``reset``."""
        epoch = self._epoch()
        out: list[KvEventBatch] = []
        current: list[ReplicaKvEvents] = []
        count = size = 0
        for run in pending:
            first = True
            for part in self._parts(run.events):
                piece = dataclasses.replace(run, events=part, reset=run.reset and first,
                                            dropped=run.dropped if first else 0)
                first = False
                weight = len(KV_WIRE.dumps(piece))
                if current and (count + len(part) > self.max_events
                                or size + weight > self.max_body_bytes):
                    out.append(KvEventBatch(self.agent_id, epoch, tuple(current)))
                    current, count, size = [], 0, 0
                current.append(piece)
                count += len(part)
                size += weight
        if current:
            out.append(KvEventBatch(self.agent_id, epoch, tuple(current)))
        return out

    def _parts(self, events: Sequence[KvEvent]) -> list[tuple[KvEvent, ...]]:
        """``events`` in order, cut so no part holds over :attr:`max_events` events or about
        :attr:`max_body_bytes` (one event never exceeds it: ``KvKeyer`` bounds its keys)."""
        parts: list[tuple[KvEvent, ...]] = []
        current: list[KvEvent] = []
        size = 0
        for event in events:
            weight = len(KV_WIRE.dumps(event)) + 1
            if current and (len(current) >= self.max_events
                            or size + weight > self.max_body_bytes - 512):
                parts.append(tuple(current))
                current, size = [], 0
            current.append(event)
            size += weight
        parts.append(tuple(current))
        return parts

    async def flush(self) -> None:
        """Send what is pending. A batch the sink did not take loses its runs' events, so a
        reset of each is queued at once (sent with the next flush, whatever the engine says
        meanwhile); ``reregister`` resets every stream."""
        self._full.clear()
        if not self._pending:
            return
        pending, self._pending, self._held = self._pending, [], 0
        for batch in self.batches(pending):
            try:
                ack = await self._sink(batch)
            except (ConnectionError, OSError, WireError) as exc:
                _LOG.info("KV events not relayed: %s", exc)
                for run in batch.replicas:  # what it held of them is wrong now: reset at once
                    held = self._streams.get(run.key)
                    if held is not None:
                        held[0].restart()
                        self._take(dataclasses.replace(run, reset=True, dropped=0, events=()))
                continue
            if ack.reregister:
                self._restart_all()

    async def aclose(self) -> None:
        tasks = [task for _stream, task in self._streams.values()]
        self._streams.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
