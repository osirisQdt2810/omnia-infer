"""``TokenizerPool`` over real ``spawn`` lanes: a job answered, sticky lanes, busy while a lane
starts and at its depth, the timeout (the job runs on), a dead or killed lane process restarting
after its pause, a stranger dialing in refused, populate, and ``aclose`` reaping every process.
Every pool is closed, its processes reaped, whatever a test asserts; waits are bounded by events (a
job's answer), never by wall-clock throughput."""

from __future__ import annotations

import asyncio
import json

import pytest

from omnia_infer.inference.serving.prompts.local import TokenizeJob
from omnia_infer.inference.serving.prompts.pool import TokenizerPool
from tests.fakes.tokenizer_files import dying_entry, slow_entry

#: Long enough for a lane's process to start on a slow runner.
START = 60.0


def _job(files, millis: int = 0, body: bytes = b"{}") -> TokenizeJob:
    return TokenizeJob(files, "m", "/v1/completions", body, 16, inline_chars=millis)


@pytest.fixture()
async def pools():
    made: list[TokenizerPool] = []

    def make(lanes: int = 1, **settings) -> TokenizerPool:
        pool = TokenizerPool(lanes, entry=settings.pop("entry", slow_entry))
        for name, value in settings.items():
            setattr(pool, name, value)
        made.append(pool)
        return pool

    yield make
    for pool in made:
        await pool.aclose()


def _processes(pool: TokenizerPool) -> list:
    return [lane.process for lane in pool._lanes if lane.process is not None]


def test_available_needs_both_packages(monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name: None if name == "jinja2" else real(name))
    assert TokenizerPool.available() is False


def test_lanes_default_to_a_core_share_and_keys_stick(monkeypatch):
    import os

    monkeypatch.setattr(os, "cpu_count", lambda: 48)
    assert TokenizerPool().lanes == 4
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    assert TokenizerPool().lanes == 1
    pool = TokenizerPool(3)
    assert pool.lane(7) is pool.lane(7 + 3) and pool.lane(7) is not pool.lane(8)


async def test_a_real_lane_tokenises(byte_level):
    pool = TokenizerPool(1)
    try:
        pool.timeout_seconds = START
        body = json.dumps({"model": "m", "prompt": "the river " * 20,
                           "add_special_tokens": False}).encode()
        result = await pool.submit(TokenizeJob(byte_level, "m", "/v1/completions", body, 4),
                                   lane_key=5)
        assert result.status == "ok" and result.prompt_tokens > 0 and result.keys
    finally:
        await pool.aclose()


async def test_a_job_answers_and_the_same_key_meets_the_same_process(pools, byte_level):
    pool = pools(2, timeout_seconds=START)
    first = await pool.submit(_job(byte_level), lane_key=4)
    again = await pool.submit(_job(byte_level), lane_key=6)
    other = await pool.submit(_job(byte_level), lane_key=5)
    assert first.status == again.status == other.status == "ok"
    assert first.detail == again.detail != other.detail  # the lane's process id


async def test_a_full_lane_is_busy_and_a_slow_job_times_out_but_runs_on(pools, byte_level):
    pool = pools(lane_depth=1, timeout_seconds=START)
    assert (await pool.submit(_job(byte_level), lane_key=0)).status == "ok"  # started
    pool.timeout_seconds = 0.05
    slow = await pool.submit(_job(byte_level, millis=1500), lane_key=0)
    assert slow.status == "timeout"
    assert pool.lane(0).pending == 1
    assert (await pool.submit(_job(byte_level), lane_key=0)).status == "busy"
    pool.populate(_job(byte_level), lane_key=0)  # dropped: busy
    assert pool.lane(0).pending == 1
    while pool.lane(0).pending:
        await asyncio.sleep(0.05)
    pool.timeout_seconds = START
    assert (await pool.submit(_job(byte_level), lane_key=0)).status == "ok"


async def test_a_lane_whose_process_dies_restarts_after_its_pause(pools, byte_level):
    pool = pools(entry=dying_entry, timeout_seconds=START, restart_seconds=0.2,
                 max_restart_seconds=0.4)
    assert (await pool.submit(_job(byte_level), lane_key=0)).status == "broken"
    lane = pool.lane(0)
    assert lane.broken and lane.process is None
    assert (await pool.submit(_job(byte_level), lane_key=0)).status == "broken"
    while lane.broken:
        await asyncio.sleep(0.05)
    pool.entry_name = f"{slow_entry.__module__}:{slow_entry.__qualname__}"
    assert (await pool.submit(_job(byte_level), lane_key=0)).status == "ok"


async def test_a_killed_lane_process_is_started_again(pools, byte_level):
    pool = pools(timeout_seconds=START, restart_seconds=0.1)
    first = await pool.submit(_job(byte_level), lane_key=0)
    lane = pool.lane(0)
    (process,) = _processes(pool)
    process.kill()
    process.join(START)
    while lane.ready:  # its connection's end is read on the loop
        await asyncio.sleep(0.02)
    assert (await pool.submit(_job(byte_level), lane_key=0)).status == "broken"
    while lane.broken:
        await asyncio.sleep(0.02)
    again = await pool.submit(_job(byte_level), lane_key=0)
    assert again.status == "ok" and again.detail != first.detail
    assert not process.is_alive()


async def test_a_lane_still_starting_is_busy(pools, byte_level):
    pool = pools(timeout_seconds=0.0001)
    assert (await pool.submit(_job(byte_level), lane_key=0)).status == "busy"
    await pool.lane(0).starting
    pool.timeout_seconds = START
    assert (await pool.submit(_job(byte_level), lane_key=0)).status == "ok"


async def test_a_stranger_dialing_in_is_refused(pools, byte_level):
    pool = pools(timeout_seconds=START)
    await pool.submit(_job(byte_level), lane_key=0)
    port, _secret = await pool.listening()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"wrong:0\n")
    assert await reader.read() == b""  # closed
    writer.close()
    assert (await pool.submit(_job(byte_level), lane_key=0)).status == "ok"


async def test_populate_runs_in_the_background(pools, byte_level):
    pool = pools(timeout_seconds=START)
    await pool.submit(_job(byte_level), lane_key=0)
    pool.populate(_job(byte_level, millis=10), lane_key=0)
    assert pool.lane(0).pending == 1
    while pool.lane(0).pending:
        await asyncio.sleep(0.02)


async def test_aclose_reaps_every_process(byte_level):
    pool = TokenizerPool(2, entry=slow_entry)
    pool.timeout_seconds = START
    await pool.submit(_job(byte_level), lane_key=0)
    await pool.submit(_job(byte_level), lane_key=1)
    processes = _processes(pool)
    assert len(processes) == 2
    await pool.aclose()
    assert all(not p.is_alive() for p in processes)
    assert (await pool.submit(_job(byte_level), lane_key=0)).status == "broken"


async def test_warm_starts_every_lane(pools, byte_level):
    pool = pools(2, timeout_seconds=START)
    pool.warm(byte_level)
    await asyncio.sleep(0)
    await asyncio.gather(*(lane.starting for lane in pool._lanes))
    assert len(_processes(pool)) == 2 and all(lane.ready for lane in pool._lanes)
    assert (await pool.submit(_job(byte_level), lane_key=1)).status == "ok"


def test_warm_without_a_loop_waits_for_the_first_job(byte_level):
    pool = TokenizerPool(1)
    pool.warm(byte_level)
    assert pool.lane(0).starting is None


def test_nothing_of_it_is_imported_until_a_lane_starts():
    """A desktop (no KV pool) never loads a process pool, the tokenizer or the template engine:
    importing the whole server, and building a pool, leaves them out."""
    import os
    import subprocess
    import sys

    import omnia_infer

    source = str(__import__("pathlib").Path(omnia_infer.__file__).resolve().parents[1])
    script = ("import sys, omnia_infer.server.bootstrap.container, omnia_infer.cli\n"
              "from omnia_infer.inference.serving.prompts import TokenizerPool\n"
              "TokenizerPool(2).available()\n"
              "bad = [m for m in ('multiprocessing', 'concurrent.futures.process', 'tokenizers',"
              " 'jinja2') if m in sys.modules]\n"
              "print(bad)\n")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": source}, timeout=120, check=True)
    assert done.stdout.strip() == "[]"


async def test_a_lane_that_never_dials_back_is_broken_and_its_process_reaped(pools, byte_level,
                                                                             monkeypatch):
    from omnia_infer.inference.serving.prompts import pool as lanes

    pool = pools(timeout_seconds=START, restart_seconds=30.0)
    monkeypatch.setattr(lanes, "_START_SECONDS", 0.2)
    monkeypatch.setattr(pool, "expect", lambda said: asyncio.get_running_loop().create_future())
    assert (await pool.submit(_job(byte_level), lane_key=0)).status == "broken"
    lane = pool.lane(0)
    await asyncio.sleep(0)
    assert lane.broken and lane.process is None and not lane.ready


async def test_lanes_starting_together_share_one_listener(pools, monkeypatch):
    pool = pools(4)
    loop = asyncio.get_running_loop()
    real, made = loop.create_server, []

    async def counted(*args, **kwargs):
        made.append(1)
        await asyncio.sleep(0)  # the yield where a second start used to slip in
        return await real(*args, **kwargs)

    monkeypatch.setattr(loop, "create_server", counted)
    ports = await asyncio.gather(*(pool.listening() for _ in range(4)))
    assert len(made) == 1 and len({port for port, _secret in ports}) == 1


async def test_a_warm_up_respects_the_lanes_depth(pools, byte_level):
    pool = pools(lane_depth=1, timeout_seconds=START)
    assert (await pool.submit(_job(byte_level), lane_key=0)).status == "ok"  # started
    pool.timeout_seconds = 0.05
    assert (await pool.submit(_job(byte_level, millis=1500), lane_key=0)).status == "timeout"
    pool.warm(byte_level)
    for _ in range(3):
        await asyncio.sleep(0)
    assert pool.lane(0).pending == 1  # skipped: a later request loads the tokenizer


async def test_a_warm_up_that_fails_leaves_the_shared_lane_serving(pools, byte_level, tmp_path):
    from omnia_infer.inference.serving.prompts.files import TokenizerFiles

    (tmp_path / "tokenizer.json").write_text("not a tokenizer", encoding="utf-8")
    broken = TokenizerFiles.of(tmp_path)
    pool = pools(timeout_seconds=START)
    first = await pool.submit(_job(byte_level), lane_key=0)
    pool.warm(broken)
    for _ in range(3):
        await asyncio.sleep(0)
    again = await pool.submit(_job(byte_level), lane_key=0)  # answered after the warm-up's
    assert again.status == "ok" and again.detail == first.detail  # the same process
    assert not pool.lane(0).broken


async def test_a_cold_start_and_its_answer_share_one_timeout(monkeypatch):
    """The lane's start spends 70 of the 100 ms: the answer gets the 30 left (a fake clock)."""
    from omnia_infer.inference.serving.prompts import pool as lanes

    now = [100.0]
    monkeypatch.setattr(lanes, "time", type("Clock", (), {"monotonic": lambda: now[0]}))

    class Lane:
        ready = broken = False
        pending = 0

        def start(self):
            now[0] += 0.07
            self.ready = True
            done = asyncio.get_running_loop().create_future()
            done.set_result(None)
            return done

        def send(self, job):
            return asyncio.get_running_loop().create_future()  # never answered

    pool = TokenizerPool(1)
    pool._lanes = [Lane()]
    real, given = asyncio.wait_for, []

    async def wait_for(future, timeout):
        given.append(timeout)
        if len(given) == 1:
            return await real(future, timeout)
        future.cancel()
        raise asyncio.TimeoutError

    monkeypatch.setattr(asyncio, "wait_for", wait_for)
    result = await pool.submit(object(), lane_key=0)
    assert result.status == "timeout"
    assert given[0] == pytest.approx(0.1) and given[1] == pytest.approx(0.03)


async def test_aclose_does_not_wait_on_a_connection_that_never_said_who_it_is(pools, byte_level):
    pool = pools(timeout_seconds=START)
    await pool.submit(_job(byte_level), lane_key=0)
    port, _secret = await pool.listening()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    for _ in range(3):
        await asyncio.sleep(0)
    await asyncio.wait_for(pool.aclose(), START)  # a guard against a hang, not a bound
    assert await reader.read() == b""  # the pool hung up on it
    writer.close()
