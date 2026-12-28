"""``EngineProcess``: launched when it is ordered, ready once its health answers, and it says why
when it does not come up; ``end`` stops its whole tree, once, for everyone who asks."""

from __future__ import annotations

import asyncio
import socket
from types import SimpleNamespace

import pytest

from omnia_infer.agent.processes.engine_process import EngineProcess, ProcessHost
from omnia_infer.core.contracts.admission.refusals import InsufficientMemory
from omnia_infer.core.contracts.agent.messages import LoadOrder
from omnia_infer.core.contracts.agent.node import PortTaken, ReplicaStartFailed
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.contracts.kv.source import EngineKvEvents
from tests.helpers import free_port, gpu, until

LAUNCH = WorkerLaunch(("engine",), env={"FROM": "launch", "CUDA_VISIBLE_DEVICES": "7"})


class Tree:
    """A process tree that ends when it is asked to, unless it is ``deaf``."""

    pid = 4242

    def __init__(self, code=None, deaf=False):
        self.code, self.deaf, self.asked = code, deaf, []

    def poll(self):
        return self.code

    def terminate(self):
        self.asked.append("terminate")
        if not self.deaf:
            self.code = 0

    def kill(self):
        self.asked.append("kill")
        self.code = -9

    async def exited(self, within):
        return self.code is not None

    async def gone(self, within):
        return True


class Launcher:
    def __init__(self, tree=None, says=b""):
        self.tree, self.says, self.started = tree or Tree(), says, []

    def start(self, launch, *, env, log):
        log.write(self.says)
        self.started.append((launch, env))
        return self.tree


@pytest.fixture
def start(tmp_path, monkeypatch):
    """``start(launcher, *statuses)``: a run whose health answers ``statuses``, the last one
    for good; none: nobody answers."""
    monkeypatch.setattr(EngineProcess, "startup_poll_seconds", 0.001)

    def start(launcher, *statuses, launch=LAUNCH, port=0, device=None):
        host = ProcessHost(tmp_path, launcher)
        answers = list(statuses)

        async def get(url, timeout):
            if not answers:
                raise OSError("not up")
            return SimpleNamespace(
                status_code=answers.pop(0) if len(answers) > 1 else answers[0])

        host._client = SimpleNamespace(get=get)
        return host.start(LoadOrder("m#1", device or gpu(0), model="m", generation=1,
                                    port=port or free_port()), launch)

    return start


async def test_it_is_launched_at_once_and_ready_when_its_health_answers(start):
    launcher = Launcher()
    run = start(launcher, 503, 503, 200, device=gpu(3))
    [(launch, env)] = launcher.started
    assert launch is LAUNCH and run.pid == 4242 and run.poll() is None
    assert (env["FROM"], env["CUDA_VISIBLE_DEVICES"]) == ("launch", "3"), "its device's own"
    await run.spawned()
    await run.ready()


async def test_one_that_exits_while_it_starts_says_why(start):
    run = start(Launcher(Tree(code=1), says=b"loading\nmodel file not found: x\n"))
    with pytest.raises(ReplicaStartFailed) as failed:
        await run.ready()
    assert str(failed.value) == ("'m' exited with code 1 during startup: model file not found: x; "
                                 "see logs/m.log")


async def test_what_it_says_names_a_file_without_its_folders(start):
    """It goes to whoever asked for the model (``503``); the log has the whole."""
    run = start(Launcher(Tree(code=1), says=(
        b'  File "/opt/engines/vllm/lib/python3.12/site-packages/vllm/errors.py", line 7\n'
        b"cannot map C:\\Users\\Learner Two\\AppData\\a.bin\n"
        b"torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n")))
    with pytest.raises(InsufficientMemory) as failed:
        await run.ready()
    assert str(failed.value) == (
        "'m' ran out of GPU memory while starting on nvidia:0: File \"errors.py\", line 7 | cannot "
        "map a.bin | torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB; see "
        "logs/m.log")


async def test_one_that_ran_out_of_gpu_memory_is_insufficient_memory(start):
    """vLLM's warm-up dies of a CUDA OOM: ``insufficient_memory``, not a generic failure."""
    run = start(Launcher(Tree(code=1), says=b"INFO profiling\ntorch.OutOfMemoryError: CUDA out of "
                                            b"memory. Tried to allocate 2.00 GiB\n"), device=gpu(3))
    with pytest.raises(InsufficientMemory, match="'m' ran out of GPU memory while starting on "
                                                 "nvidia:3: ") as raised:
        await run.ready()
    assert raised.value.reason_code == "insufficient_memory"


async def test_one_that_never_serves_is_given_up(start, monkeypatch):
    monkeypatch.setattr(EngineProcess, "startup_timeout_seconds", 0.02)
    with pytest.raises(ReplicaStartFailed, match="did not become ready within"):
        await start(Launcher(), 503).ready()


async def test_one_that_is_stopped_while_it_starts_says_so(start):
    run = start(Launcher(), 503)
    waiting = asyncio.ensure_future(run.ready())
    await asyncio.sleep(0.01)
    await run.end("not wanted any more")
    with pytest.raises(ReplicaStartFailed, match="'m' was stopped while starting"):
        await waiting


@pytest.mark.parametrize("events", [False, True], ids=["its port", "its KV events' port"])
async def test_a_taken_port_starts_nothing(start, events):
    launcher = Launcher()
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        with pytest.raises(PortTaken, match="KV events" if events else f"port {port} is in use"):
            start(launcher, port=0 if events else port, launch=WorkerLaunch(
                ("engine",), kv_events=EngineKvEvents(f"tcp://127.0.0.1:{port}", "vllm")
                if events else None))
    assert launcher.started == []


async def test_it_is_asked_to_stop_and_killed_only_when_it_does_not(start):
    polite, deaf = Tree(), Tree(deaf=True)
    await start(Launcher(polite)).end("idle")
    await start(Launcher(deaf)).end("idle")
    assert polite.asked == ["terminate"] and deaf.asked == ["terminate", "kill"]


async def test_everyone_waits_for_the_one_end_and_nobody_who_leaves_stops_it(start, monkeypatch):
    tree, left = Tree(), asyncio.Event()
    run = start(Launcher(tree))

    async def gone(within):
        await left.wait()
        return True

    monkeypatch.setattr(tree, "gone", gone)
    first, second = (asyncio.ensure_future(run.end("idle")) for _ in range(2))
    await until(lambda: tree.asked)
    first.cancel()
    await asyncio.sleep(0.01)
    assert run.ending and not second.done()
    left.set()
    await second
    assert tree.asked == ["terminate"]
