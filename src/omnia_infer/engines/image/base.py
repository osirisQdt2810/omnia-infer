"""``ImageEngine``: the kind base every image engine shares."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer_client.schemas.common import Kind

from omnia_infer.engines.engine import Engine


class ImageEngine(Engine):
    kind: ClassVar[Kind] = Kind.IMAGE
    generations_path: ClassVar[str] = "/v1/images/generations"
