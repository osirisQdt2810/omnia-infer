"""``python -m omnia_infer.workers.image.image_main``: the image worker's process.

Speaks ``POST /v1/images/generations`` over the stdlib
:class:`~omnia_infer.workers.common.WorkerServer` (0.5's ``diffusers_server.py`` used
FastAPI/uvicorn, which this engine's own venv does not install, §2.2).
"""

from __future__ import annotations

import base64
import json

from omnia_infer.workers.common import RequestError as WorkerRequestError
from omnia_infer.workers.common import WorkerArgs, WorkerServer, retitle
from omnia_infer.workers.image.image_pipeline import ImagePipeline


def _size(value: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in value.lower().split("x", 1))
    except Exception:  # noqa: BLE001 - any malformed value lands on the default
        return 1024, 1024
    return max(256, width - width % 8), max(256, height - height % 8)


class ImageApp:
    def __init__(self, pipeline: ImagePipeline) -> None:
        self.pipeline = pipeline

    def ready(self) -> bool:
        return True  # loads lazily, on the first generation (0.5's behaviour, unchanged)

    def handle(self, method: str, path: str, headers: dict, body: bytes
              ) -> tuple[int, bytes, str]:
        if method != "POST" or path.rstrip("/") != "/v1/images/generations":
            raise WorkerRequestError(f"no route for {method} {path}")
        try:
            request = json.loads(body or b"{}")
        except ValueError as exc:
            raise WorkerRequestError("the request body must be JSON") from exc
        prompt = request.get("prompt", "") if isinstance(request, dict) else ""
        if not isinstance(prompt, str) or not prompt.strip():
            raise WorkerRequestError("prompt is required")
        width, height = _size(request.get("size", "1024x1024"))
        try:
            image = self.pipeline.generate(prompt, width, height)
        except Exception as exc:  # noqa: BLE001 - boundary: one clear message, never a traceback
            raise WorkerRequestError(f"image generation failed: {exc}") from exc
        import io

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        payload = {"created": 0,
                  "data": [{"b64_json": base64.b64encode(buffer.getvalue()).decode("ascii")}]}
        return 200, json.dumps(payload).encode("utf-8"), "application/json"


def main() -> None:
    retitle("omnia-infer: image")
    parser = WorkerArgs.parser("omnia-infer image worker")
    parser.add_argument("--model", required=True)
    # SDXL-Turbo and FLUX-schnell are distilled to a handful of steps; a full SDXL wants ~30.
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--no-cpu-offload", action="store_true",
                        help="keep the whole pipeline resident on the GPU")
    parser.add_argument("--device", default="nvidia", choices=("nvidia", "rocm", "apple", "cpu"))
    namespace = parser.parse_args()
    args = WorkerArgs.from_namespace(namespace)
    pipeline = ImagePipeline(namespace.model, steps=namespace.steps,
                             cpu_offload=not namespace.no_cpu_offload, backend=namespace.device)
    WorkerServer(ImageApp(pipeline), args).serve_forever()


if __name__ == "__main__":
    main()
