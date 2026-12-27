"""The gateway channel's scenarios (D16, D30), ``contracts/conformance/gateway/v1/scenarios/``:
scripted exchanges replayed against a real ``GatewayChannel`` and ``AdmissionBroker`` over fake
pools (no engine, no clock: pings off), each worker a raw stream of frames. Every frame a worker
is answered with must be the vector's, in order; a replica is named by its place in its pool
(``replica:<n>``) and a wait at the supervisor counts as none, the only values that differ run
to run.

The answers are golden: regenerate them with ``OMNIA_INFER_UPDATE_GOLDEN=1`` (the steps stay as
written) and review the diff."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.envelope import Envelope
from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.inference.serving.broker import AdmissionBroker
from omnia_infer.inference.serving.gateway.messages import GATEWAY_WIRE, Frame, Hello, Welcome
from omnia_infer.inference.serving.model_manager import ModelManager
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.server.services.failures import UnknownModel
from omnia_infer.server.services.gateway.channel import GatewayChannel
from tests.helpers import FakeWorkers, fake_probe, gpu

VECTORS = Path(__file__).resolve().parents[2] / "contracts" / "conformance" / "gateway" / "v1"
SCENARIOS = sorted((VECTORS / "scenarios").glob("*.jsonl"))
UPDATE = os.environ.get("OMNIA_INFER_UPDATE_GOLDEN") == "1"
SECRET, VERSION = "scenario-secret", "0.18.0"
WELCOME = Welcome(7, False, "", "http://control.example", "http://admin.example", "")


class Resolver:
    """The supervisor's resolver: every pool's model resolves to it; any other is unknown."""

    def __init__(self, refs: list[ModelRef]) -> None:
        self.refs = refs

    def named(self, kind, model_id, mode):
        for ref in self.refs:
            if ref.id == model_id and (mode is None or ref.mode is mode):
                return ref
        raise UnknownModel(f"{model_id!r} is not a model this server has ever heard of",
                           model=model_id)

    async def ensure(self, ref):
        self.named("", ref.id, ref.mode)


class Replay:
    def __init__(self, header: dict, tmp_path: Path) -> None:
        self.header = header
        self.tmp_path = tmp_path
        self.pools: dict[str, WorkerPool] = {}
        self.streams: dict[str, tuple[asyncio.StreamReader, asyncio.StreamWriter]] = {}
        self.inbox: dict[str, list] = {}
        self.readers: list[asyncio.Task] = []

    async def start(self) -> None:
        refs, probes = [], [gpu(index) for index in range(len(self.header["pools"]))]
        manager = ModelManager({"nvidia": fake_probe(probes)}, max_gpus=len(probes))
        for spec in self.header["pools"]:
            ref = ModelRef(spec["model"], Mode(spec["mode"]))
            pool = WorkerPool(spec["model"], 0, self.tmp_path,
                              launch_factory=lambda port, device, offload: None,
                              max_concurrency=spec["sequence_limit"],
                              max_replicas=spec["replicas"], fair_queues=spec["fair"],
                              routing=RoutingSettings() if spec["replicas"] > 1 else None)
            manager.register(ref, "text", pool, "nvidia", "vllm")
            for _ in range(spec["replicas"]):
                worker, queue = pool._new_replica()
                queue.depth = spec["depth"]
                worker.begin(manager._place_for(manager._entries[ref]), 60.0)
                await worker.started()
            if spec.get("kv_block_tokens"):
                self._keyed(pool, spec["kv_block_tokens"])
            self.pools[str(ref)] = pool
            refs.append(ref)
        self.channel = GatewayChannel(AdmissionBroker(manager), Resolver(refs), SECRET,
                                      version=VERSION, welcome=lambda pid: WELCOME)
        self.port = await self.channel.start()

    def _keyed(self, pool: WorkerPool, block_tokens: int) -> None:
        """0.19 (D31): its replicas stream KV events at ``block_tokens``, and the supervisor
        keys a worker's prompt with the synthetic byte-level tokenizer, in process."""
        pytest.importorskip("tokenizers")
        pytest.importorskip("jinja2")
        from omnia_infer.inference.engines.kv.source import EngineKvEvents
        from omnia_infer.inference.engines.launch import WorkerLaunch
        from omnia_infer.inference.serving.prompts import (
            EngineTokenizer,
            PromptKeyer,
            TokenizerFiles,
        )
        from tests.fakes.tokenizer_files import InlineLanes, build

        files = TokenizerFiles.of(build("byte_level", self.tmp_path / "tokenizer"))
        pool.prompts = PromptKeyer(pool.model_id, files, InlineLanes(), EngineTokenizer())
        for worker in pool.workers:
            worker.launch_spec = WorkerLaunch(("fake",), kv_events=EngineKvEvents(
                "tcp://127.0.0.1:9", "vllm", "", "/tokenize"))
            pool.chooser.memory.kv.reset(f"{worker.replica_id}/{worker.generation}",
                                         block_tokens)

    async def connect(self, worker: str, secret: str = SECRET) -> None:
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        self.streams[worker] = (reader, writer)
        self.inbox[worker] = []
        self.readers.append(asyncio.ensure_future(self._reading(worker, reader)))
        Envelope.write(writer, Frame.of(Hello(worker, 1, VERSION, 1, secret)).dumps())

    async def _reading(self, worker: str, reader: asyncio.StreamReader) -> None:
        while True:
            payload = await Envelope.read(reader)
            inbox = self.inbox.get(worker)  # this step's, read after the frame came
            if inbox is None:
                return
            if payload is None:
                inbox.append("closed")
                return
            inbox.append(self.normalized(GATEWAY_WIRE.encode(Frame.loads(payload))))

    async def send(self, worker: str, frame: dict) -> None:
        _reader, writer = self.streams[worker]
        Envelope.write(writer, json.dumps(frame).encode())
        await writer.drain()

    async def quiet(self) -> dict[str, list]:
        """What each worker was answered since the last step (nothing more coming)."""
        await self.settle()
        answered = {worker: list(frames) for worker, frames in self.inbox.items() if frames}
        self.inbox = {worker: [] for worker in self.inbox}
        return answered

    @staticmethod
    async def settle() -> None:
        for _ in range(60):
            await asyncio.sleep(0)
        await asyncio.sleep(0.05)
        for _ in range(60):
            await asyncio.sleep(0)

    def normalized(self, data: dict) -> dict:
        admitted = data.get("admitted")
        if admitted is not None:
            index = next(i for pool in self.pools.values()
                         for i, w in enumerate(pool.workers)
                         if admitted.get("key") == f"{w.replica_id}/{w.generation}")
            admitted["key"] = admitted["base_url"] = f"replica:{index}"
            admitted.pop("waited_seconds", None)
        return data

    async def lose(self, worker: str) -> None:
        _reader, writer = self.streams.pop(worker)
        self.inbox.pop(worker)
        writer.close()

    def counts(self) -> dict:
        return {name: [[q.in_flight, q.waiting, w.streams]
                       for w, q in zip(pool.workers, pool._queues, strict=True)]
                for name, pool in self.pools.items()}

    async def stop(self) -> None:
        for _reader, writer in self.streams.values():
            writer.close()
        for task in self.readers:
            task.cancel()
        await self.channel.stop()


def test_there_are_scenarios():
    assert len(SCENARIOS) >= 6


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
async def test_each_scenario_is_answered_exactly(path, tmp_path, monkeypatch):
    monkeypatch.setattr(GatewayChannel, "ping_seconds", 3600.0)
    FakeWorkers(monkeypatch)
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    header, steps = lines[0], lines[1:]
    replay = Replay(header, tmp_path)
    await replay.start()
    recorded = [header]
    try:
        for step in steps:
            if "hello" in step:
                await replay.connect(step["hello"], step.get("secret", SECRET))
                answered = await replay.quiet()
            elif "send" in step:
                await replay.send(step["worker"], step["send"])
                answered = await replay.quiet()
            else:
                await replay.lose(step["lose"])
                answered = await replay.quiet()
            out = {k: v for k, v in step.items() if k not in ("expect", "expect_counts")}
            out["expect"] = answered
            if "lose" in step or "expect_counts" in step:
                out["expect_counts"] = replay.counts()
            recorded.append(out)
            if not UPDATE:
                assert answered == step["expect"], step
                if "expect_counts" in step:
                    assert replay.counts() == step["expect_counts"], step
    finally:
        await replay.stop()
    if UPDATE:
        path.write_text("".join(json.dumps(line, sort_keys=True) + "\n" for line in recorded),
                        encoding="utf-8")
