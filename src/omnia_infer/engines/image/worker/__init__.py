"""The image worker (diffusers), run by ``python -m omnia_infer.engines.image.worker``.

    __main__.py   the process entry point: ``app.main()``
    app.py        ImageApp, main(): the ``POST /v1/images/generations`` front
    pipeline.py   ImagePipeline: one diffusion model, loaded on first use
"""

from omnia_infer.engines.image.diffusers.worker.pipeline import ImagePipeline
from omnia_infer.engines.image.worker.app import ImageApp, main

__all__ = ["ImageApp", "ImagePipeline", "main"]
