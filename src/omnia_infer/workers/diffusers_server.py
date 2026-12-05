"""A text-to-image server speaking the OpenAI ``/v1/images/generations`` shape.

Run as its OWN process, like vLLM and for the same reason: killing a process is the only
reliable way to give a GPU's memory back. Unloading a diffusion pipeline inside a long-lived
server leaves the allocator fragmented and the card still spoken for, which would defeat the
idle timer this whole service exists for.

Diffusion is not an LLM and vLLM cannot serve it — but Omnia does not need to know that. Its
``openai_compatible`` provider already posts to ``/images/generations`` and reads
``data[0].b64_json``, so speaking that shape here means the add-on needs no new provider, no
new code, and no idea which kind of model is behind the URL.

Started by the gateway already pinned to one device (``CUDA_VISIBLE_DEVICES`` /
``HIP_VISIBLE_DEVICES``), so this module never chooses a GPU and cannot take one it was not given.
``--device`` only says which KIND it is: ``nvidia`` / ``rocm`` (torch's "cuda"), ``apple`` (MPS)
or ``cpu``.
"""

from __future__ import annotations

import argparse
import base64
import io

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from omnia_infer.workers.images import ImagePipeline


class ImageRequest(BaseModel):
    """The subset of the OpenAI images payload that means anything for a local pipeline."""

    prompt: str = ""
    model: str = ""
    size: str = "1024x1024"
    n: int = 1
    response_format: str = "b64_json"


class DiffusersServer:
    """The HTTP front of one :class:`ImagePipeline`: its health, and its generations."""

    def __init__(self, pipeline: ImagePipeline) -> None:
        self.pipeline = pipeline

    def app(self) -> FastAPI:
        app = FastAPI(title="omnia image engine")
        app.add_api_route("/health", self.health, methods=["GET"])
        app.add_api_route("/v1/images/generations", self.generate, methods=["POST"])
        return app

    def health(self) -> JSONResponse:
        """Up, but not necessarily loaded — the gateway polls this to know the process is
        alive."""
        return JSONResponse({"ok": True, "loaded": self.pipeline.loaded})

    def generate(self, request: ImageRequest) -> JSONResponse:
        """One image, returned as base64 in the OpenAI envelope."""
        if not request.prompt.strip():
            return JSONResponse(
                {"error": {"message": "prompt is required", "type": "invalid_request"}},
                status_code=400,
            )
        width, height = self._size(request.size)
        try:
            image = self.pipeline.generate(request.prompt, width, height)
        except Exception as exc:  # noqa: BLE001 - boundary: one clear message, never a traceback
            return JSONResponse(
                {"error": {"message": f"image generation failed: {exc}",
                           "type": "engine_error"}},
                status_code=500,
            )
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return JSONResponse(
            {
                "created": 0,
                "data": [{"b64_json": base64.b64encode(buffer.getvalue()).decode("ascii")}],
            }
        )

    @staticmethod
    def _size(value: str) -> tuple[int, int]:
        """Parse ``"1024x1024"``, falling back rather than failing on something unparseable.

        A bad size is not worth refusing a generation over: the caller gets a picture at the
        default size, which is what it would have asked for if it had not been mistaken.
        """
        try:
            width, height = (int(part) for part in value.lower().split("x", 1))
        except Exception:  # noqa: BLE001 - any malformed value lands on the default
            return 1024, 1024
        # Rounded to the multiple of 8 the UNet requires; a stray 1023 would raise deep inside it.
        return max(256, width - width % 8), max(256, height - height % 8)


def main() -> None:
    parser = argparse.ArgumentParser(description="omnia image engine")
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    # SDXL-Turbo and FLUX-schnell are distilled to a handful of steps; a full SDXL wants ~30.
    # Exposed because it is the one knob that trades seconds for quality, and the right answer
    # depends on which weights the operator pointed this at.
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument(
        "--no-cpu-offload",
        action="store_true",
        help="keep the whole pipeline resident on the GPU (faster, ~9.5 GiB instead of ~4)",
    )
    parser.add_argument("--device", default="nvidia",
                        choices=("nvidia", "rocm", "apple", "cpu"))
    args = parser.parse_args()
    pipeline = ImagePipeline(args.model, steps=args.steps, cpu_offload=not args.no_cpu_offload,
                             backend=args.device)
    uvicorn.run(DiffusersServer(pipeline).app(), host=args.host, port=args.port,
                log_level="info")


if __name__ == "__main__":
    main()
