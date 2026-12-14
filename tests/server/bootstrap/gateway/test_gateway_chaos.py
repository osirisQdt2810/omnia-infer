"""A multi-process gateway when its processes die (0.18): a worker killed mid-load loses only the
connections it had accepted, a stopped one is fenced and replaced, a stream it relayed ends and
frees its slot; the supervisor stopped with streams in flight lets them finish first, and killed
outright takes its workers with it. Since 1.0: a recycle under 64 clients fails no request
(POSIX: one worker at a time; Windows: a rebind, whose reset backlog is counted), and a worker
killed while the others wait on accept is recovered on every OS (Windows: by binding the socket
again). Real worker processes; the waits are on state, never on
time, with generous bounds for a slow runner. POSIX signals are skipped on Windows; the kill
and drain paths run everywhere.

The workers are whatever ``OMNIA_INFER_GATEWAY_COMMAND`` names (1.1: CI's ``go-gateway`` job
runs this file against the native worker), else omnia-infer's own Python worker.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import signal
import subprocess
import sys

import httpx
import pytest

from omnia_infer.server.bootstrap.commands.node.gateway import COMMAND_ENV
from omnia_infer.server.bootstrap.gateway.fleet import GatewayWorkers
from tests.fakes.gateway_cluster import ClusterEngine, FakeGatewayCluster, seed_pool

pytestmark = pytest.mark.timeout(300)
POSIX_ONLY = pytest.mark.skipif(os.name == "nt", reason="a POSIX signal")
#: Windows: a worker's exit there binds the socket again and replaces every worker (1.0, D36),
#: so these tests' one-worker-restarted assertions are POSIX's;
#: ``test_a_killed_worker_is_recovered_on_every_os`` is the Windows leg's.
WINDOWS_KILL = pytest.mark.xfail(os.name == "nt", strict=False,
                                 reason="Windows replaces every worker after an exit")
TENANTS = "[tenants]\n"


@pytest.fixture(autouse=True)
def gateway_command(monkeypatch):
    """The workers under test: the outside's executable, else this Python's ``-m omnia_infer``
    (the ceiling rig's supervisor process inherits it too)."""
    monkeypatch.setenv(COMMAND_ENV, os.environ.get(COMMAND_ENV) or json.dumps(
        [sys.executable, "-m", "omnia_infer"]))


async def _until(done, timeout: float = 60.0) -> None:
    await FakeGatewayCluster.until(done, timeout)


async def _chat(url: str, token: str, *, stream: bool = False, tokens: int = 1) -> object:
    """One request on a connection of its own: its answer, or the transport error it met."""
    body = {"model": "fake", "max_tokens": tokens, "user": "t",
            "messages": [{"role": "user", "content": "hi"}]}
    if stream:
        body["stream"] = True
    try:
        async with httpx.AsyncClient(base_url=url, timeout=120.0, headers={
                "Authorization": f"Bearer {token}"}) as client:
            response = await client.post("/v1/chat/completions", json=body)
            return response
    except httpx.TransportError as exc:
        return exc


def _member(cluster: FakeGatewayCluster, worker_id: str):
    return next(m for m in cluster.fleet._members if m.spec.worker_id == worker_id)


def _holding(cluster: FakeGatewayCluster) -> str:
    """A worker holding at least one admitted request."""
    broker = cluster.channel._broker
    return next(worker for worker, _number in broker._tickets)


@contextlib.asynccontextmanager
async def _running(cluster: FakeGatewayCluster, engines: list[ClusterEngine]):
    try:
        async with cluster:
            try:
                yield
            finally:
                for engine in engines:
                    if engine.step is not None:
                        for _ in range(1000):
                            engine.step.release()
    finally:
        for engine in engines:
            engine.task.cancel()
        await asyncio.gather(*(e.task for e in engines), return_exceptions=True)


@pytest.fixture
def quick_fleet(monkeypatch):
    monkeypatch.setattr(GatewayWorkers, "restart_seconds", 0.2)
    # Not shorter: starting a worker on Windows can hold the supervisor's loop for a moment,
    # and a fence at 1.5 s killed healthy workers there (a two-core runner was also seen
    # leaving one 4.2 s behind on its pongs): 10 s there.
    monkeypatch.setattr(GatewayWorkers, "fence_seconds", 10.0 if os.name == "nt" else 4.0)


@WINDOWS_KILL
async def test_a_worker_killed_mid_load_loses_only_its_own_connections(tmp_path, quick_fleet):
    cluster = FakeGatewayCluster(tmp_path / "home", workers=3, config=TENANTS)
    engines = [ClusterEngine(tokens=1, stepped=True), ClusterEngine(tokens=1, stepped=True)]
    pool = await seed_pool(cluster.container, "fake", engines)
    token = cluster.container.tokens.issue("t")
    async with _running(cluster, engines):
        sent = [asyncio.ensure_future(_chat(cluster.url, token)) for _ in range(6)]
        await _until(lambda: sum(e.running for e in engines) == 4 and pool.waiting() == 2)
        victim = _holding(cluster)
        broker = cluster.channel._broker
        # Its own: what it holds and what it waits for (how the kernel spread the six
        # connections is its own business: on Windows one worker may take them all).
        own = (sum(1 for worker, _n in broker._tickets if worker == victim)
               + sum(1 for worker, _c in broker._calls if worker == victim))
        member = _member(cluster, victim)
        old_pid = member.tree.pid
        member.tree.kill()
        await _until(lambda: victim not in cluster.channel.connected()
                     or cluster.fleet.pid_of(victim) != old_pid)
        for engine in engines:
            for _ in range(10):
                engine.step.release()
        answers = await asyncio.gather(*sent)
        failed = [a for a in answers if isinstance(a, httpx.TransportError)]
        assert 1 <= len(failed) == own
        assert all(a.status_code == 200 for a in answers if not isinstance(a, Exception))
        await _until(lambda: pool.in_flight() == 0 and pool.waiting() == 0)
        await _until(lambda: victim in cluster.channel.ready()
                     and cluster.fleet.pid_of(victim) not in (0, old_pid))
        ledger = cluster.container.quota_ledger
        assert all(victim not in account.holdings for account in ledger._accounts.values())
        later = await asyncio.gather(*(_chat(cluster.url, token) for _ in range(6)))
        assert [a.status_code for a in later] == [200] * 6


@POSIX_ONLY
async def test_a_stopped_worker_is_fenced_replaced_and_its_slots_freed(tmp_path, quick_fleet):
    cluster = FakeGatewayCluster(tmp_path / "home", workers=2)
    engine = ClusterEngine(tokens=1, stepped=True)
    pool = await seed_pool(cluster.container, "fake", [engine], sequence_limit=4)
    token = cluster.container.tokens.issue("t")
    async with _running(cluster, [engine]):
        sent = [asyncio.ensure_future(_chat(cluster.url, token)) for _ in range(4)]
        await _until(lambda: engine.running == 4)
        victim = _holding(cluster)
        old_pid = cluster.fleet.pid_of(victim)
        held = sum(1 for worker, _n in cluster.channel._broker._tickets if worker == victim)
        os.kill(old_pid, signal.SIGSTOP)
        await _until(lambda: cluster.fleet.pid_of(victim) not in (0, old_pid)
                     and victim in cluster.channel.ready())
        assert pool.in_flight() == 4 - held
        for _ in range(10):
            engine.step.release()
        answers = await asyncio.gather(*sent)
        assert sum(isinstance(a, httpx.Response) and a.status_code == 200
                   for a in answers) == 4 - held
        await _until(lambda: pool.in_flight() == 0)


@WINDOWS_KILL
async def test_a_stream_whose_worker_dies_ends_and_frees_its_slot(tmp_path, quick_fleet):
    cluster = FakeGatewayCluster(tmp_path / "home", workers=2, config=TENANTS)
    engine = ClusterEngine(tokens=200, tokens_per_s=20.0)
    pool = await seed_pool(cluster.container, "fake", [engine], sequence_limit=1)
    token = cluster.container.tokens.issue("t")
    async with _running(cluster, [engine]):
        streaming = asyncio.ensure_future(_chat(cluster.url, token, stream=True, tokens=200))
        broker = cluster.channel._broker
        await _until(lambda: len(broker._streams) == 1)
        [(victim, _ticket)] = list(broker._streams)
        room = pool._queues[0]
        assert room._streams == 1 and pool.workers[0].streams == 1
        _member(cluster, victim).tree.kill()
        answer = await streaming
        assert isinstance(answer, httpx.TransportError) or "[DONE]" not in answer.text
        await _until(lambda: room._streams == 0 and pool.workers[0].streams == 0)
        later = await _chat(cluster.url, token)
        assert later.status_code == 200  # the one slot is free again


async def test_a_recycle_under_64_clients(tmp_path, quick_fleet):
    """POSIX: the workers are replaced one at a time and no request fails. Windows: a recycle
    is a rebind (only one worker accepts there), so the connections queued on the old socket
    at that moment are reset: counted and printed, and serving resumes. The 64 clients are
    ``omnia-infer bench`` in a process of its own, as real clients are: in the supervisor's
    loop they would starve it on a slow runner."""
    cluster = FakeGatewayCluster(tmp_path / "home", workers=3)
    engines = [ClusterEngine(tokens=1), ClusterEngine(tokens=1)]
    await seed_pool(cluster.container, "fake", engines, sequence_limit=64)
    token = cluster.container.tokens.issue("t")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))))
    env = {**os.environ, "OMNIA_INFER_API_KEY": token, "PYTHONPATH": os.pathsep.join(
        [os.path.join(root, "src"), root, os.environ.get("PYTHONPATH", "")])}
    lines: list[dict] = []

    async def read(stream) -> None:
        while line := await stream.readline():
            with contextlib.suppress(ValueError):
                lines.append(json.loads(line))

    def served() -> list[dict]:
        return [line for line in lines if line.get("event") == "request"]

    async with _running(cluster, engines):
        before = {s.worker_id for s in cluster.fleet.specs}
        bench = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "omnia_infer", "bench", "--url", cluster.url, "--model",
            "fake", "--concurrency", "64", "--duration", "600", "--warmup", "0",
            "--max-tokens", "1", "--per-request", "--quiet", env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        reading = asyncio.ensure_future(read(bench.stdout))
        try:
            await _until(lambda: len(served()) >= 64, 120)
            assert await cluster.fleet.recycle() == 3
            await _until(lambda: not cluster.fleet.recycling, 120)
            after = len(served())
            await _until(lambda: len(served()) >= after + 64, 120)  # the new workers too
        finally:
            bench.kill()
            await bench.wait()
            await reading
        assert {s.worker_id for s in cluster.fleet.specs}.isdisjoint(before)
    failed = [line for line in served() if not line.get("ok")]
    print(f"{len(failed)} of {len(served())} failed across the recycle")  # noqa: T201
    assert len(served()) >= 128
    if os.name != "nt":
        assert failed == []


async def test_a_killed_worker_is_recovered_on_every_os(tmp_path, quick_fleet):
    """A worker killed while the others wait on accept (Windows: the case that poisoned the
    shared socket in 0.18): new requests are answered again, by a restart on POSIX and by a
    rebind on Windows. How long recovery took is printed, never bounded here."""
    import time

    cluster = FakeGatewayCluster(tmp_path / "home", workers=3)
    engines = [ClusterEngine(tokens=1)]
    await seed_pool(cluster.container, "fake", engines)
    token = cluster.container.tokens.issue("t")
    async with _running(cluster, engines):
        assert (await _chat(cluster.url, token)).status_code == 200
        victim = cluster.fleet.specs[0].worker_id
        _member(cluster, victim).tree.kill()
        killed = time.monotonic()
        streak = 0
        for _ in range(3000):
            answer = await _chat(cluster.url, token)
            ok = isinstance(answer, httpx.Response) and answer.status_code == 200
            streak = streak + 1 if ok else 0
            if streak == 6:
                break
            await asyncio.sleep(0.02)
        assert streak == 6
        print(f"recovered {time.monotonic() - killed:.2f}s after the kill")  # noqa: T201
        await _until(lambda: len(cluster.channel.ready()) == 3, 120)


class Rig:
    """The ceiling rig as a real supervisor process: ``serve --workers N`` over fake engines."""

    def __init__(self, tmp_path, workers: int = 2) -> None:
        self.argv = [sys.executable, "-m", "tests.fakes.ceiling", "--workers", str(workers),
                     "--engines", "1", "--sequence-limit", "8", "--tokens", "20",
                     "--tokens-per-s", "20", "--home", str(tmp_path / "rig-home")]
        self.process: asyncio.subprocess.Process | None = None
        self.serving: dict = {}
        self.worker_pids: list[int] = []
        self._lines: list[str] = []
        self._reading: asyncio.Task | None = None

    async def start(self) -> None:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))))))
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(
            [os.path.join(root, "src"), root, os.environ.get("PYTHONPATH", "")])}
        self.process = await asyncio.create_subprocess_exec(
            *self.argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env=env, start_new_session=os.name != "nt")
        self.serving = json.loads(await asyncio.wait_for(self.process.stdout.readline(), 120))
        self._reading = asyncio.ensure_future(self._read())
        await _until(lambda: len(self.worker_pids) == 2
                     and sum("ready" in line for line in self._lines) >= 2, 120)

    async def _read(self) -> None:
        while line := (await self.process.stderr.readline()).decode(errors="replace"):
            self._lines.append(line)
            found = re.search(r"gateway worker gw-\d+ started \(pid (\d+)\)", line)
            if found:
                self.worker_pids.append(int(found.group(1)))

    async def stop(self) -> None:
        if self.process is not None and self.process.returncode is None:
            self.process.kill()
            await self.process.wait()
        for pid in [*self.worker_pids, *self.serving.get("engines", [])]:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL if os.name != "nt" else signal.SIGTERM)
        if self._reading is not None:
            self._reading.cancel()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    try:  # a zombie is not alive
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True,
                               text=True, check=False).stdout.strip()
    except OSError:
        return True
    return bool(state) and not state.startswith("Z")


async def _stream(url: str, token: str, began: asyncio.Event) -> str:
    """A streamed chat: ``began`` set at its first chunk; its whole text."""
    body = {"model": "fake", "max_tokens": 20, "stream": True,
            "messages": [{"role": "user", "content": "hi"}]}
    async with httpx.AsyncClient(base_url=url, timeout=120.0, headers={
            "Authorization": f"Bearer {token}"}) as client:
        async with client.stream("POST", "/v1/chat/completions", json=body) as response:
            assert response.status_code == 200
            text = ""
            async for chunk in response.aiter_text():
                text += chunk
                began.set()
            return text


@POSIX_ONLY
async def test_a_stopped_supervisor_lets_its_streams_finish(tmp_path):
    rig = Rig(tmp_path)
    try:
        await rig.start()
        url, token = rig.serving["url"], rig.serving["token"]
        began = [asyncio.Event() for _ in range(4)]
        streams = [asyncio.ensure_future(_stream(url, token, b)) for b in began]
        await asyncio.wait_for(asyncio.gather(*(b.wait() for b in began)), 120)
        rig.process.send_signal(signal.SIGTERM)
        texts = await asyncio.wait_for(asyncio.gather(*streams), 120)
        assert all(t.count("tok") == 20 and "[DONE]" in t for t in texts)
        assert await asyncio.wait_for(rig.process.wait(), 120) == 0
        await _until(lambda: not any(_alive(pid) for pid in rig.worker_pids), 60)
    finally:
        await rig.stop()


async def test_a_killed_supervisor_takes_its_workers_with_it(tmp_path):
    rig = Rig(tmp_path)
    try:
        await rig.start()
        rig.process.kill()
        await rig.process.wait()
        if os.name != "nt":
            await _until(lambda: not any(_alive(pid) for pid in rig.worker_pids), 60)
        port = int(rig.serving["url"].rsplit(":", 1)[1])

        async def closed() -> bool:
            try:
                _reader, writer = await asyncio.open_connection("127.0.0.1", port)
            except OSError:
                return True
            writer.close()
            return False

        for _ in range(600):
            if await closed():
                break
            await asyncio.sleep(0.1)
        assert await closed()
    finally:
        await rig.stop()
