"""``JobBoard``: runs steps in order, progress never goes back, a job can be cancelled, and a
full queue raises ``Busy`` immediately."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.coordinator.admin.jobs.board import JobBoard
from omnia_infer.core.errors import Busy, InferFailure
from tests.helpers import until


class StepTo:
    def __init__(self, percent, delay=0.0):
        self.percent = percent
        self.delay = delay

    async def run(self, progress, cancel):
        if self.delay:
            await asyncio.sleep(self.delay)
        progress.set(self.percent)


class FailingStep:
    async def run(self, progress, cancel):
        raise InferFailure("boom", extra=1)


class CancellableStep:
    async def run(self, progress, cancel):
        while not cancel.cancelled:
            await asyncio.sleep(0.005)


async def test_a_job_runs_its_steps_in_order_and_finishes_done():
    board = JobBoard()
    job = board.submit("prepare", "m", [StepTo(30), StepTo(70)])
    await until(lambda: board.get(job.id).state in ("done", "failed"))
    assert job.state == "done" and job.percent == 100.0


async def test_a_failed_step_marks_the_job_failed_with_its_code():
    board = JobBoard()
    job = board.submit("prepare", "m", [FailingStep()])
    await until(lambda: board.get(job.id).state == "failed")
    assert job.error_code == "engine_error" and job.message == "boom"


async def test_a_client_is_told_why_without_the_folders_and_the_log_has_the_whole(caplog):
    said = "pip exited with code 1:\nNo space left on device: '/srv/omnia/engines/tts/a.so'"

    class Full:
        async def run(self, progress, cancel):
            raise OSError(said)

    board = JobBoard()
    job = board.submit("prepare", "m", [Full()])
    await until(lambda: board.get(job.id).state == "failed")
    assert job.to_schema().message == "pip exited with code 1:\nNo space left on device: 'a.so'"
    assert job.message == said, "the command line's: whose machine it is"
    assert f"prepare m failed: {said}" in caplog.text


async def test_cancelling_stops_a_running_job():
    board = JobBoard()
    job = board.submit("prepare", "m", [CancellableStep()])
    await asyncio.sleep(0.01)
    board.cancel(job.id)
    await until(lambda: board.get(job.id).state == "cancelled")


async def test_the_queue_refuses_past_its_depth():
    board = JobBoard()
    board.max_queued = 1
    first = board.submit("prepare", "a", [CancellableStep()])
    second = board.submit("prepare", "b", [CancellableStep()])
    with pytest.raises(Busy):
        board.submit("prepare", "c", [CancellableStep()])
    board.cancel(first.id)
    board.cancel(second.id)
    await until(lambda: board.get(first.id).state == "cancelled")
    await until(lambda: board.get(second.id).state == "cancelled")


async def test_list_and_get():
    board = JobBoard()
    job = board.submit("prepare", "m", [StepTo(100)])
    await until(lambda: board.get(job.id).state == "done")
    assert job.id in [j.id for j in board.list()]


class RecordingStep:
    """Appends ``name`` to ``order`` while it runs, after a short delay — long enough that a
    second job submitted right after would start concurrently if the board let it."""

    def __init__(self, name: str, order: list[str], delay: float = 0.02) -> None:
        self.name = name
        self.order = order
        self.delay = delay

    async def run(self, progress, cancel):
        self.order.append(f"{self.name}:start")
        await asyncio.sleep(self.delay)
        self.order.append(f"{self.name}:end")
        progress.set(100.0)


async def test_two_jobs_never_run_at_once():
    """The real bug this guards: two prepares of one engine building the same venv
    concurrently — proven here by two jobs whose steps would interleave if run as separate
    tasks, and must not."""
    board = JobBoard()
    order: list[str] = []
    first = board.submit("prepare", "a", [RecordingStep("a", order)])
    second = board.submit("prepare", "b", [RecordingStep("b", order)])

    await until(lambda: board.get(first.id).state == "done")
    await until(lambda: board.get(second.id).state == "done")

    assert order == ["a:start", "a:end", "b:start", "b:end"]


class StopsWhenCancelled:
    """A step that stops by raising once it is cancelled, as an env build or a download does."""

    async def run(self, progress, cancel):
        while not cancel.cancelled:
            await asyncio.sleep(0.005)
        raise RuntimeError("the install was cancelled")


async def test_a_step_that_raises_because_it_was_cancelled_ends_cancelled_not_failed():
    board = JobBoard()
    job = board.submit("prepare", "m", [StopsWhenCancelled()])
    await asyncio.sleep(0.01)
    board.cancel(job.id)
    await until(lambda: board.get(job.id).state not in ("queued", "running"))
    assert (job.state, job.error_code, job.message) == ("cancelled", None, "")


async def test_what_its_steps_freed_is_summed_into_the_job():
    class Frees(StepTo):
        def __init__(self, mib):
            super().__init__(50)
            self.freed_mib = mib

    board = JobBoard()
    job = board.submit("remove", "m", [Frees(300), Frees(200)])
    await until(lambda: board.get(job.id).state == "done")
    assert job.freed_mib == 500 and job.to_schema().freed_mib == 500
