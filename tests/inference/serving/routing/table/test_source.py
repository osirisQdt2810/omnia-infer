"""``RecordedRouteTableSource``: replays snapshots in order, answers a stale watcher at once and
wakes a current one on ``advance``; ``EnsureRefused`` is what the coordinator's own refusal
(``EngineBusy``) is, so the gateway maps it without knowing the coordinator."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.inference.serving.routing.table.routes import ModelRoutes, RouteTableSnapshot
from omnia_infer.inference.serving.routing.table.source import (
    EnsureRefused,
    RecordedRouteTableSource,
)
from omnia_infer.inference.serving.scheduling.placement import EngineBusy

ROW = ModelRoutes("qwen3-4b", "gpu")
FIRST = RouteTableSnapshot(9, 1, (ROW,))
SECOND = RouteTableSnapshot(9, 2, ())


def test_it_advances_and_keeps_the_last():
    source = RecordedRouteTableSource([FIRST, SECOND])
    assert source.routes(ModelRef("qwen3-4b", Mode.GPU)) is ROW
    assert source.routes(ModelRef("qwen3-4b", Mode.CPU)) is None
    assert source.advance() is SECOND
    assert source.advance() is SECOND
    assert source.routes(ModelRef("qwen3-4b", Mode.GPU)) is None


def test_it_needs_a_snapshot():
    with pytest.raises(ValueError):
        RecordedRouteTableSource([])


async def test_a_watch_answers_at_once_when_stale_and_on_advance_otherwise():
    source = RecordedRouteTableSource([FIRST, SECOND])
    assert await source.watch(0, 0, 30.0) is FIRST
    waiting = asyncio.ensure_future(source.watch(9, 1, 30.0))
    await asyncio.sleep(0)
    assert not waiting.done()
    source.advance()
    assert await asyncio.wait_for(waiting, 1.0) is SECOND
    assert await source.watch(9, 2, 0.01) is SECOND


def test_engine_busy_is_an_ensure_refused():
    assert issubclass(EngineBusy, EnsureRefused)
