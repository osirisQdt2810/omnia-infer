"""``RequestContext``: a safe client id is kept, anything else replaced; each task sees its
own; ``end`` restores what was there before."""

from __future__ import annotations

import asyncio
import re

import pytest

from omnia_infer.core.telemetry.request_context import RequestContext


def test_a_valid_id_is_kept():
    context, token = RequestContext.begin("bench-1a2b:3.x_y-z")
    try:
        assert context.request_id == "bench-1a2b:3.x_y-z"
        assert RequestContext.current() is context
    finally:
        RequestContext.end(token)


@pytest.mark.parametrize("incoming", ["a\r\nX-Evil: 1", "x" * 129, "", None, "has space",
                                      "ünïcode"])
def test_anything_unsafe_is_replaced_with_32_hex(incoming):
    context, token = RequestContext.begin(incoming)
    RequestContext.end(token)
    assert re.fullmatch(r"[0-9a-f]{32}", context.request_id)


def test_128_characters_are_kept():
    assert RequestContext.accepted("x" * 128)


def test_end_restores_the_previous_context():
    outer, outer_token = RequestContext.begin("outer")
    inner, inner_token = RequestContext.begin("inner")
    assert RequestContext.current() is inner
    RequestContext.end(inner_token)
    assert RequestContext.current() is outer
    RequestContext.end(outer_token)
    assert RequestContext.current() is None


def test_label_names_the_model_and_mode():
    context, token = RequestContext.begin("r")
    RequestContext.end(token)
    assert (context.model, context.mode) == ("", "")
    context.label("qwen", "gpu")
    assert (context.model, context.mode) == ("qwen", "gpu")


async def test_two_tasks_each_see_their_own():
    seen = {}

    async def serve(name):
        context, token = RequestContext.begin(name)
        try:
            await asyncio.sleep(0.01)
            seen[name] = RequestContext.current().request_id
        finally:
            RequestContext.end(token)

    await asyncio.gather(serve("one"), serve("two"))
    assert seen == {"one": "one", "two": "two"}
    assert RequestContext.current() is None


def test_a_request_is_for_no_tenant_until_one_is_assigned():
    context, token = RequestContext.begin(None)
    try:
        assert context.tenant == ""
        context.assign("team-a")
        assert RequestContext.current().tenant == "team-a"
    finally:
        RequestContext.end(token)
