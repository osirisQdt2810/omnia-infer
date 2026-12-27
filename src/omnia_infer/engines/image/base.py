"""``ImageEngine``: what every engine of this kind offers the gateway. A description in, a picture
out."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Kind
from omnia_infer.engines.base import Engine


class ImageEngine(Engine):
    kind: ClassVar[Kind] = Kind.IMAGE
    generations_path: ClassVar[str] = "/v1/images/generations"
