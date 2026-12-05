"""A setup job's state, as a client polls it."""

from __future__ import annotations

import pytest

from omnia_infer.server.setup.job import JobState, SetupCancelled, SetupJob


def test_before_the_first_job_it_is_idle_with_nothing_to_count():
    job = SetupJob()
    assert job.to_dict()["state"] == "idle" and job.percent == -1 and not job.running


def test_a_job_with_nothing_to_fetch_starts_applying():
    job = SetupJob.start({"mode": "cpu"}, planned=0)
    assert job.state == JobState.APPLYING and job.percent == -1 and job.running


def test_the_percent_counts_every_file_and_stops_short_of_100_until_done():
    job = SetupJob.start({}, planned=1000)
    first = job.progress("a")
    first(300, 600)
    assert job.percent == 30
    first(600, 600)
    second = job.progress("b")  # the first file's bytes are carried over
    second(200, 400)
    assert (job.name, job.percent) == ("b", 80)
    second(400, 400)
    assert job.percent == 99
    job.finish(JobState.DONE)
    assert job.percent == 100 and (job.step, job.name) == ("", "")


def _fetch_steps(job: SetupJob, steps: list[tuple[str, list[int]]]) -> list[int]:
    """Run ``steps`` as the runner does (``begin`` per fetch, then its files), noting every
    percent a client could poll."""
    seen = []
    for step, sizes in steps:
        job.begin(JobState.FETCHING, step, step)
        seen.append(job.percent)
        for index, size in enumerate(sizes):
            tick = job.progress(f"{step}-{index}")
            for done in (0, size // 2, size):
                tick(done, size)
                seen.append(job.percent)
    job.begin(JobState.APPLYING, "apply")
    seen.append(job.percent)
    job.finish(JobState.DONE)
    seen.append(job.percent)
    return seen


@pytest.mark.parametrize("steps", [
    [("engine", [600]), ("model", [400])],
    [("engine", [300]), ("gpu_libs", [200, 100]), ("model", [400])],
], ids=["two steps", "three steps"])
def test_a_step_change_keeps_the_last_files_bytes_so_the_percent_never_goes_back(steps):
    job = SetupJob.start({}, planned=sum(sum(sizes) for _step, sizes in steps))
    seen = _fetch_steps(job, steps)
    assert seen == sorted(seen), seen
    assert seen[-2:] == [99, 100]  # everything fetched, then done
    assert job.finished == job.planned


def test_a_cancelled_job_ends_its_download_from_the_progress_callback():
    job = SetupJob.start({}, planned=10)
    tick = job.progress("a")
    tick(1, 10)
    job.cancel()
    with pytest.raises(SetupCancelled):
        tick(2, 10)


def test_a_failure_keeps_its_code_and_message():
    job = SetupJob.start({}, planned=10)
    job.begin(JobState.FETCHING, "model", "model.bin")
    job.finish(JobState.FAILED, "model.bin: the server answered 404", "fetch_failed")
    out = job.to_dict()
    assert (out["state"], out["step"], out["error_code"]) == ("failed", "model", "fetch_failed")
    assert not job.running
