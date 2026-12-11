"""How the gateway's own log lines look, and the one handler ``serve`` installs for them.

Holds: ``RequestIdFilter`` (stamps the current request's id on a record), ``JsonLineFormatter``
(one ASCII JSON object per line), ``TextFormatter`` (``INFO     message [id <request id>]``)
and ``LogSetup`` (one stderr handler on the root logger, in one of :data:`FORMATS`).

A gateway worker process (0.18) tags each of its lines with its id: ``INFO     [gw-1] message``
in text, a ``process`` field in JSON lines. Every other process's lines are as before.
"""

from __future__ import annotations

import datetime
import json
import logging
import sys
from typing import ClassVar, Optional, TextIO

from omnia_infer.core.telemetry.request_context import RequestContext

#: The formats ``[logging] format`` may name.
FORMATS = ("text", "json")


class RequestIdFilter(logging.Filter):
    """Stamps ``record.request_id`` with the request being served, unless the record already
    carries one; a record logged outside a request gets none."""

    def filter(self, record: logging.LogRecord) -> bool:
        context = RequestContext.current()
        if context is not None and not getattr(record, "request_id", ""):
            record.request_id = context.request_id
        return True


class JsonLineFormatter(logging.Formatter):
    """One JSON object per line, keys sorted, ASCII only (a log viewer on any platform reads
    it): ``ts``, ``level``, ``logger``, ``message``, the ``request_id`` when there is one, each
    of :attr:`FIELDS` a record carries (the access line's), ``exc`` for an exception, and the
    ``process`` it was made with (a gateway worker's id)."""

    FIELDS: ClassVar[tuple[str, ...]] = ("method", "route", "status", "model", "mode", "seconds",
                                         "first_chunk_seconds", "outcome", "client")

    def __init__(self, process: str = "") -> None:
        super().__init__()
        self.process = process

    def format(self, record: logging.LogRecord) -> str:
        line = {
            "ts": datetime.datetime.fromtimestamp(record.created, datetime.timezone.utc)
            .isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = getattr(record, "request_id", "")
        if request_id:
            line["request_id"] = request_id
        line.update({field: getattr(record, field) for field in self.FIELDS
                     if hasattr(record, field)})
        if record.exc_info:
            line["exc"] = self.formatException(record.exc_info)
        if self.process:
            line["process"] = self.process
        return json.dumps(line, ensure_ascii=True, sort_keys=True, default=str)


class TextFormatter(logging.Formatter):
    """``INFO     <message>``, with `` [id <request id>]`` only for a line logged inside a
    request, and ``[<process>] `` before the message for a gateway worker's; an exception's
    traceback follows on the next lines."""

    def __init__(self, process: str = "") -> None:
        super().__init__()
        self.tag = f"[{process}] " if process else ""

    def format(self, record: logging.LogRecord) -> str:
        request_id = getattr(record, "request_id", "")
        suffix = f" [id {request_id}]" if request_id else ""
        text = f"{record.levelname:<8} {self.tag}{record.getMessage()}{suffix}"
        if record.exc_info:
            text += "\n" + self.formatException(record.exc_info)
        return text


class LogSetup:
    """The one handler ``serve`` logs through: stderr, on the root logger, so uvicorn's own
    loggers (run with ``log_config=None``) reach it too. httpx's line per request is kept to
    warnings: the access line already says what was forwarded."""

    QUIET: ClassVar[tuple[str, ...]] = ("httpx",)
    _installed: ClassVar[Optional[logging.Handler]] = None

    @classmethod
    def configure(cls, fmt: str, stream: Optional[TextIO] = None,
                  level: int = logging.INFO, *, process: str = "") -> logging.Handler:
        """Install the handler in format ``fmt`` (on ``stream``, stderr by default), replacing
        the one an earlier call installed: calling it twice leaves one handler. ``process``:
        the tag of a gateway worker's lines ("": none).

        Raises:
            ValueError: ``fmt`` is not one of :data:`FORMATS`.
        """
        if fmt not in FORMATS:
            raise ValueError(f"the log format is one of {', '.join(FORMATS)}, not {fmt!r}")
        cls.reset()
        handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
        handler.setFormatter(JsonLineFormatter(process) if fmt == "json"
                             else TextFormatter(process))
        handler.addFilter(RequestIdFilter())
        root = logging.getLogger()
        root.addHandler(handler)
        root.setLevel(level)
        for name in cls.QUIET:
            logging.getLogger(name).setLevel(max(level, logging.WARNING))
        cls._installed = handler
        return handler

    @classmethod
    def reset(cls) -> None:
        """Remove the handler :meth:`configure` installed, if any."""
        if cls._installed is not None:
            logging.getLogger().removeHandler(cls._installed)
            cls._installed = None
