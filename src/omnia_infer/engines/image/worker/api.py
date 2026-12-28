"""``ImagesApi``: ``POST /v1/images/generations``, the same for every engine that makes pictures."""

from __future__ import annotations

import base64
import io
from typing import Any, Mapping

from omnia_infer.engines.image.worker.base import ImageGenerator
from omnia_infer.engines.worker.server import Reply, RequestError, WorkerApi, as_json


class ImagesApi(WorkerApi):
    worker: ImageGenerator

    def routes(self):
        return {"POST /v1/images/generations": self.generations}

    def generations(self, _headers: Mapping[str, str], body: bytes) -> Reply:
        request = self.json_object(body)
        prompt = request.get("prompt", "")
        if not isinstance(prompt, str) or not prompt.strip():
            raise RequestError("prompt is required")
        try:
            image = self.worker.generate(prompt, *self._size(request.get("size", "1024x1024")))
        except Exception as exc:  # noqa: BLE001 - boundary: one clear message, never a traceback
            raise RequestError(f"image generation failed: {exc}") from exc
        png = io.BytesIO()
        image.save(png, format="PNG")
        return as_json({"created": 0,
                        "data": [{"b64_json": base64.b64encode(png.getvalue()).decode("ascii")}]})

    @staticmethod
    def _size(value: Any) -> tuple[int, int]:
        """Width and height, each cut to a multiple of 8 and at least 256."""
        try:
            width, height = (int(part) for part in value.lower().split("x", 1))
        except Exception:  # noqa: BLE001 - any malformed value lands on the default
            return 1024, 1024
        return max(256, width - width % 8), max(256, height - height % 8)
