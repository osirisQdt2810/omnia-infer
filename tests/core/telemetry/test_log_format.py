"""The gateway's log lines: one ASCII JSON object, or ``LEVEL message [id ...]``; the request id
stamped only inside a request; one handler however often it is configured."""

from __future__ import annotations

import io
import json
import logging
import sys

import pytest

from omnia_infer.core.telemetry.log_format import (
    JsonLineFormatter,
    LogSetup,
    RequestIdFilter,
    TextFormatter,
)
from omnia_infer.core.telemetry.request_context import RequestContext


def _record(message="hello", level=logging.INFO, exc_info=None, **extra):
    record = logging.LogRecord("omnia_infer.test", level, __file__, 1, message, (), exc_info)
    record.__dict__.update(extra)
    return record


class TestJsonLines:
    def test_the_fields_of_one_line(self):
        line = json.loads(JsonLineFormatter().format(_record(
            request_id="r1", method="POST", route="/v1/chat/completions", status=200,
            seconds=0.5, unknown="dropped")))
        assert line["message"] == "hello" and line["level"] == "INFO"
        assert line["logger"] == "omnia_infer.test" and line["ts"].endswith("+00:00")
        assert line["request_id"] == "r1"
        assert {k: line[k] for k in ("method", "route", "status", "seconds")} == {
            "method": "POST", "route": "/v1/chat/completions", "status": 200, "seconds": 0.5}
        assert "unknown" not in line and "model" not in line

    def test_it_is_one_ascii_line(self):
        text = JsonLineFormatter().format(_record("xin chào\nsecond"))
        assert "\n" not in text and text.isascii()
        assert json.loads(text)["message"] == "xin chào\nsecond"

    def test_an_exception_is_in_exc(self):
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            record = _record(exc_info=sys.exc_info())
        assert "RuntimeError: boom" in json.loads(JsonLineFormatter().format(record))["exc"]

    def test_outside_a_request_there_is_no_request_id(self):
        assert "request_id" not in json.loads(JsonLineFormatter().format(_record()))


class TestText:
    def test_the_id_suffix_appears_only_inside_a_request(self):
        record = _record()
        RequestIdFilter().filter(record)
        assert TextFormatter().format(record) == "INFO     hello"
        _context, token = RequestContext.begin("req-7")
        try:
            inside = _record()
            RequestIdFilter().filter(inside)
        finally:
            RequestContext.end(token)
        assert TextFormatter().format(inside) == "INFO     hello [id req-7]"

    def test_a_traceback_follows_on_the_next_lines(self):
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            record = _record(exc_info=sys.exc_info())
        lines = TextFormatter().format(record).splitlines()
        assert lines[0] == "INFO     hello" and lines[1].startswith("Traceback")
        assert lines[-1] == "RuntimeError: boom"

    def test_a_record_carrying_its_own_id_keeps_it(self):
        _context, token = RequestContext.begin("current")
        try:
            record = _record(request_id="own")
            RequestIdFilter().filter(record)
        finally:
            RequestContext.end(token)
        assert record.request_id == "own"


class TestLogSetup:
    @pytest.fixture(autouse=True)
    def _clean(self):
        level = logging.getLogger().level
        yield
        LogSetup.reset()
        logging.getLogger().setLevel(level)

    def test_configuring_twice_leaves_one_handler(self):
        before = list(logging.getLogger().handlers)
        LogSetup.configure("text", io.StringIO())
        handler = LogSetup.configure("json", io.StringIO())
        added = [h for h in logging.getLogger().handlers if h not in before]
        assert added == [handler]
        assert isinstance(handler.formatter, JsonLineFormatter)

    def test_reset_removes_it(self):
        before = list(logging.getLogger().handlers)
        LogSetup.configure("text", io.StringIO())
        LogSetup.reset()
        LogSetup.reset()
        assert logging.getLogger().handlers == before

    def test_a_line_goes_through_it_with_the_request_id(self):
        stream = io.StringIO()
        LogSetup.configure("json", stream)
        _context, token = RequestContext.begin("abc")
        try:
            logging.getLogger("omnia_infer.somewhere").info("loaded")
        finally:
            RequestContext.end(token)
        line = json.loads(stream.getvalue().splitlines()[-1])
        assert line["message"] == "loaded" and line["request_id"] == "abc"

    def test_an_unknown_format_is_a_value_error(self):
        with pytest.raises(ValueError, match="text, json"):
            LogSetup.configure("yaml")


def test_a_gateway_workers_lines_carry_its_id():
    import io
    import json
    import logging

    from omnia_infer.core.telemetry import LogSetup

    for fmt in ("text", "json"):
        stream = io.StringIO()
        LogSetup.configure(fmt, stream, process="gw-1")
        try:
            logging.getLogger("omnia_infer.test").info("hello")
        finally:
            LogSetup.reset()
        line = stream.getvalue().strip()
        if fmt == "text":
            assert line == "INFO     [gw-1] hello"
        else:
            assert json.loads(line)["process"] == "gw-1"
