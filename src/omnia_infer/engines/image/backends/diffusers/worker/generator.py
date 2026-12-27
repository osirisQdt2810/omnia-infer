"""``DiffusersGenerator``: one text-to-image pipeline, loaded with the first picture and kept for
the process's life. The gateway's idle timer ends that life, so nothing is unloaded here.
``DiffusersSettings``: what it is started with. ``TorchDevice``: how a pipeline is put on one kind
of device."""

from __future__ import annotations

import dataclasses
import threading
from pathlib import Path
from typing import Any, ClassVar, Mapping, Optional

from omnia_infer.engines.image.backends.diffusers.options import DiffusersOptions
from omnia_infer.engines.image.worker.base import ImageGenerator


@dataclasses.dataclass(frozen=True)
class DiffusersSettings(DiffusersOptions):
    #: What it runs on: "nvidia", "rocm", "apple" or "cpu".
    device: str = "nvidia"


@dataclasses.dataclass(frozen=True)
class TorchDevice:
    """One row of :attr:`DiffusersGenerator.DEVICES`."""

    #: What torch calls it.
    torch_name: str
    #: In half precision, from the repository's own fp16 files: half the download and half the
    #: memory, which is the difference between sharing a card and needing a second one.
    half: bool = True
    #: Whether a pipeline's parts can wait in the computer's memory (``cpu_offload``).
    offloads: bool = False


class DiffusersGenerator(ImageGenerator):
    Settings = DiffusersSettings
    DEVICES: ClassVar[Mapping[str, TorchDevice]] = {
        "nvidia": TorchDevice("cuda", offloads=True),
        "rocm": TorchDevice("cuda", offloads=True),  # torch's builds for ROCm are named so too
        "apple": TorchDevice("mps"),
        "cpu": TorchDevice("cpu", half=False),
    }

    def __init__(self, model_id: str, model_dir: Path, settings: Any = None) -> None:
        super().__init__(model_id, model_dir, settings)
        self._pipeline: Optional[Any] = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return True  # it takes a request at once, and loads with it

    def load(self) -> None:
        """Nothing yet: several gigabytes come with the first picture."""

    def describe(self) -> str:
        return "with its first picture"

    def generate(self, prompt: str, width: int, height: int) -> Any:
        steps, guidance = self.settings.steps, self.settings.guidance
        if guidance is None:
            guidance = 0.0 if steps <= 4 else 5.0
        return self._loaded_pipeline()(prompt=prompt, width=width, height=height,
                                       num_inference_steps=steps,
                                       guidance_scale=guidance).images[0]

    def _loaded_pipeline(self) -> Any:
        """Under a lock: two first requests at once would each load several gigabytes onto the
        same card, which is how a shared computer runs out of somebody else's memory."""
        with self._lock:
            if self._pipeline is None:
                self._load()
            return self._pipeline

    def _load(self) -> None:
        import torch
        from diffusers import AutoPipelineForText2Image

        device = self.DEVICES[self.settings.device]
        # Kept as soon as it is built: what follows only places it. (With forward slashes, on
        # Windows too: it may be a repository's name.)
        self._pipeline = pipeline = AutoPipelineForText2Image.from_pretrained(
            self.model_dir.as_posix(), torch_dtype=torch.float16 if device.half else torch.float32,
            variant="fp16" if device.half else None, use_safetensors=True)
        if device.offloads and self.settings.cpu_offload:
            pipeline.enable_model_cpu_offload()
        else:
            pipeline.to(device.torch_name)
        # No second pass that filters: it is another model on a card with a budget, and the prompts
        # are vocabulary words from the learner's own deck.
        if hasattr(pipeline, "safety_checker"):
            pipeline.safety_checker = None
