"""``TextEngine``: the kind base every chat/completions engine shares."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer_client.schemas.common import Kind

from omnia_infer.engines.engine import Engine


class TextEngine(Engine):
    kind: ClassVar[Kind] = Kind.TEXT
    chat_path: ClassVar[str] = "/v1/chat/completions"
    completions_path: ClassVar[str] = "/v1/completions"
