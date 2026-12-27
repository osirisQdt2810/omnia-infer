"""``TextEngine``: what every engine of this kind offers the gateway. Text in, text out."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Kind
from omnia_infer.engines.base import Engine


class TextEngine(Engine):
    kind: ClassVar[Kind] = Kind.TEXT
    chat_path: ClassVar[str] = "/v1/chat/completions"
    completions_path: ClassVar[str] = "/v1/completions"
    #: Whether it can publish its prefix cache's KV events (§6.5's ``kv_events`` capability,
    #: D25): its ``kv_events`` option then turns them on, with its launch's ``kv_events``.
    publishes_kv_events: ClassVar[bool] = False
