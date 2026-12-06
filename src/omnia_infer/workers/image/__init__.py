"""The image worker (diffusers).

    image_pipeline.py  ImagePipeline: one diffusion model, loaded on first use
    image_main.py      main(): the process entry point
"""

from omnia_infer.workers.image.image_pipeline import ImagePipeline

__all__ = ["ImagePipeline"]
