"""``omnia-infer fake-engine``: an engine with no model behind it, on one asyncio loop: health
after its load time, the models list, chat replies (whole or streamed as SSE, paced when
asked) over kept-alive connections, vLLM's gauges following the requests it holds; and as a
real process, through the command."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time

import httpx
import pytest

from omnia_infer.server.bootstrap.commands import COMMANDS
from omnia_infer.server.bootstrap.commands.node.fake_engine import (
    FakeEngineCommand,
    FakeEngineServer,
)
from tests.helpers import free_port


@pytest.fixture
async def engine():
    server = FakeEngineServer(model="m", tokens=3, load_seconds=0.2)
    started = asyncio.Event()
    task = asyncio.ensure_future(server.serve(started))
    await started.wait()
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{server.port}") as client:
        yield server, client
    task.cancel()


async def test_health_follows_the_load_time(engine):
    server, client = engine
    assert (await client.get("/health")).status_code == 503
    await asyncio.sleep(0.25)
    assert (await client.get("/health")).json() == {"ready": True}
    assert (await client.get("/v1/models")).json()["data"][0]["id"] == "m"
    assert (await client.get("/nothing")).status_code == 404


async def test_a_reply_whole_and_streamed_on_one_connection(engine):
    _server, client = engine
    whole = (await client.post("/v1/chat/completions", json={"max_tokens": 2})).json()
    assert whole["choices"][0]["message"]["content"] == "tok0 tok1 "
    async with client.stream("POST", "/v1/chat/completions", json={"stream": True}) as reply:
        lines = [line async for line in reply.aiter_lines() if line]
    assert reply.headers["content-type"] == "text/event-stream"
    assert len(lines) == 5 and lines[-1] == "data: [DONE]"
    assert json.loads(lines[0][6:])["choices"][0]["delta"]["content"] == "tok0 "


async def test_the_gauges_follow_the_requests_it_holds_and_replies_are_paced(engine):
    server, client = engine
    server.tokens_per_s = 20.0
    began = time.monotonic()
    asking = asyncio.ensure_future(client.post("/v1/chat/completions", json={"max_tokens": 4}))
    await asyncio.sleep(0.05)
    metrics = (await client.get("/metrics")).text
    assert 'vllm:num_requests_running{model_name="m"} 1.0' in metrics
    await asking
    assert time.monotonic() - began >= 0.19


def test_it_is_a_registered_command_that_needs_no_home():
    assert FakeEngineCommand in COMMANDS and FakeEngineCommand.homed is False


def test_the_command_runs_a_real_engine_process():
    port = free_port()
    process = subprocess.Popen([sys.executable, "-m", "omnia_infer", "fake-engine", "--port",
                                str(port), "--model", "x", "--tokens", "2"])
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                reply = httpx.post(f"http://127.0.0.1:{port}/v1/chat/completions", json={},
                                   timeout=5)
                break
            except httpx.TransportError:
                assert time.monotonic() < deadline
                time.sleep(0.1)
        assert reply.json()["choices"][0]["message"]["content"] == "tok0 tok1 "
    finally:
        process.terminate()
        process.wait(timeout=30)
