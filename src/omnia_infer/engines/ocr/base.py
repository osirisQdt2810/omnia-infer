"""``OcrEngine``: what every engine of this kind offers the gateway. A page's image in, its text and
layout out (1.6, D51)."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Kind
from omnia_infer.engines.base import WorkerEngine


class OcrEngine(WorkerEngine):
    kind: ClassVar[Kind] = Kind.OCR
