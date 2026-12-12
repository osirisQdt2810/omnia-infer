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


async def test_it_stops_at_once_with_a_clients_keep_alive_connection_open():
    """Found on CI (Python 3.12): ``wait_closed`` waits for every connection, so a client's
    idle keep-alive one held the stop forever. Its connections are closed first."""
    server = FakeEngineServer(model="m", tokens=1)
    started = asyncio.Event()
    task = asyncio.ensure_future(server.serve(started))
    await started.wait()
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{server.port}") as client:
        assert (await client.get("/v1/models")).status_code == 200  # kept alive
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
        assert not server._writers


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


async def test_a_prefix_cache_reports_cached_tokens_counts_and_tokenises():
    server = FakeEngineServer(model="m", kv_blocks=64, block_tokens=4)
    started = asyncio.Event()
    task = asyncio.ensure_future(server.serve(started))
    await started.wait()
    chat = {"messages": [{"role": "user", "content": "a" * 200}], "max_tokens": 1}
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{server.port}") as client:
            first = (await client.post("/v1/chat/completions", json=chat)).json()["usage"]
            again = (await client.post("/v1/chat/completions", json=chat)).json()["usage"]
            tokens = (await client.post("/tokenize", json={
                **chat, "add_generation_prompt": True})).json()["tokens"]
            async with client.stream("POST", "/v1/chat/completions", json={
                    **chat, "stream": True, "stream_options": {"include_usage": True}}) as r:
                lines = [line async for line in r.aiter_lines() if line]
            metrics = (await client.get("/metrics")).text
    finally:
        task.cancel()
    assert first["prompt_tokens_details"]["cached_tokens"] == 0
    assert again["prompt_tokens"] == len(tokens) == len(FakeEngineServer.tokens_of(chat))
    assert again["prompt_tokens_details"]["cached_tokens"] == len(tokens) // 4 * 4
    assert json.loads(lines[-2][6:])["usage"]["prompt_tokens"] == len(tokens)
    assert f"vllm:prefix_cache_queries_total{{model_name=\"m\"}} {3.0 * len(tokens)}" in metrics


async def test_with_a_tokenizer_it_tokenises_as_the_routing_process_does(tmp_path):
    """0.19: ``--tokenizer DIR``: its ``/tokenize`` and its prefix cache read the real tokenizer
    and template, so the routing process's own keys match what it caches."""
    pytest.importorskip("tokenizers")
    from omnia_infer.inference.serving.prompts import LocalTokenizer, TokenizerFiles
    from tests.fakes.tokenizer_files import build

    directory = build("byte_level", tmp_path / "t")
    server = FakeEngineServer(model="m", tokens=1, kv_blocks=64, tokenizer=str(directory))
    started = asyncio.Event()
    task = asyncio.ensure_future(server.serve(started))
    await started.wait()
    chat = {"messages": [{"role": "user", "content": "the tide " * 40}]}
    asked = {"model": "m", **chat, "add_generation_prompt": True, "add_special_tokens": False}
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{server.port}") as client:
            tokens = (await client.post("/tokenize", json=asked)).json()["tokens"]
            first = (await client.post("/v1/chat/completions", json=chat)).json()
            again = (await client.post("/v1/chat/completions", json=chat)).json()
    finally:
        task.cancel()
    assert tokens == LocalTokenizer(TokenizerFiles.of(directory)).ids(asked)
    assert first["usage"]["prompt_tokens"] == len(tokens)
    assert again["usage"]["prompt_tokens_details"]["cached_tokens"] >= len(tokens) - 16


def test_a_tokenizer_directory_without_files_stops_it(tmp_path):
    with pytest.raises(SystemExit, match="no tokenizer.json"):
        FakeEngineServer(model="m", tokenizer=str(tmp_path))
