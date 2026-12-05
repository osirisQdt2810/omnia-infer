"""One text-to-image pipeline (diffusers), loaded on first use and kept for the process's life.

The gateway's idle timer is what ends that life, so there is nothing to unload here — the whole
process goes.
"""

from __future__ import annotations

import threading
from typing import Any, Optional


class ImagePipeline:
    """A diffusion model on the device the process was pinned to, and one image at a time."""

    def __init__(self, model_id: str, *, steps: int = 4, cpu_offload: bool = True,
                 backend: str = "nvidia") -> None:
        self.model_id = model_id
        #: SDXL-Turbo and FLUX-schnell are distilled to a handful of steps; a full SDXL wants ~30.
        self.steps = steps
        self.cpu_offload = cpu_offload
        #: ``nvidia`` / ``rocm`` (torch's "cuda"), ``apple`` (MPS) or ``cpu``.
        self.backend = backend
        self._pipeline: Optional[Any] = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None

    def load(self) -> Any:
        """Build the pipeline, once, under a lock.

        Under a lock because two concurrent first requests would otherwise each load several
        gigabytes onto the same card — which on a shared box is how you take somebody else's
        memory by accident.
        """
        with self._lock:
            if self._pipeline is not None:
                return self._pipeline
            import torch
            from diffusers import AutoPipelineForText2Image

            gpu = self.backend in ("nvidia", "rocm")  # ROCm builds of torch answer as "cuda"
            # Kept as soon as it is built, as before: what follows only places it.
            self._pipeline = pipeline = AutoPipelineForText2Image.from_pretrained(
                self.model_id,
                # fp16 where it runs well (a GPU or Apple's MPS); a CPU wants fp32.
                torch_dtype=torch.float32 if self.backend == "cpu" else torch.float16,
                # fp16 weights where the repo has them: half the download and half the VRAM,
                # which is the difference between sharing this card and needing a second one.
                variant=None if self.backend == "cpu" else "fp16",
                use_safetensors=True,
            )
            if not gpu:
                pipeline.to("mps" if self.backend == "apple" else "cpu")
            elif self.cpu_offload:
                # Components live in system RAM and move to the card only for the step that
                # needs them. ~4 GiB resident instead of ~9.5, at a few seconds per image.
                #
                # On by default because of what this machine is: the card is shared with seven
                # other people and the text model is on it too. Holding 9.5 GiB continuously to
                # save three seconds on an occasional picture is the wrong side of that trade. An
                # operator whose card is their own can turn it off.
                pipeline.enable_model_cpu_offload()
            else:
                pipeline.to("cuda")
            # No NSFW filter pass: it is a second model on a card with a budget, and the prompts
            # here are vocabulary words from the user's own deck.
            if hasattr(pipeline, "safety_checker"):
                pipeline.safety_checker = None
            return pipeline

    def generate(self, prompt: str, width: int, height: int) -> Any:
        """One image (a PIL image) for ``prompt``, loading the pipeline first if needed."""
        pipeline = self.load()
        return pipeline(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=self.steps,
            guidance_scale=0.0 if self.steps <= 4 else 5.0,
        ).images[0]
