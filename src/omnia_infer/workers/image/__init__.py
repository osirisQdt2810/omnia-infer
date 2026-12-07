"""The image worker (diffusers), run by ``python -m omnia_infer.workers.image``.

    __main__.py   the process entry point: ``app.main()``
    app.py        ImageApp, main(): the ``POST /v1/images/generations`` front
    pipeline.py   ImagePipeline: one diffusion model, loaded on first use
"""

from omnia_infer.workers.image.app import ImageApp, main
from omnia_infer.workers.image.pipeline import ImagePipeline

__all__ = ["ImageApp", "ImagePipeline", "main"]
