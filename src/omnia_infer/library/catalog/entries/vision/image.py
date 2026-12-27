"""Image generation: SDXL-Turbo. Pinned the same way the GGUF text models are (§7): only the
fp16 safetensors variant ``ImagePipeline`` actually loads (``variant="fp16"``), never the fp32
duplicates or the ONNX split pipeline the worker never asks for."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.library.catalog.entries.weights import WEIGHTS
from omnia_infer.library.catalog.models import ModeFit, ModelSpec, ModelVariant

IMAGE_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="sdxl-turbo", kind=Kind.IMAGE, name="SDXL Turbo", licence="OpenRAIL++",
        family="SDXL Turbo",
        variants=(ModelVariant(
            engine="diffusers", modes=(Mode.CPU, Mode.GPU),
            platforms=(PlatformPattern.ANY,),
            assets=WEIGHTS["sdxl-turbo/fp16"],
            # Needs ~9 GB without CPU offload (§2.4's planning value). The CPU figure is never
            # offered — DiffusersEngine's CPU build is declared not viable — but
            # AvailabilityResolver still needs it to report "too slow" rather than hiding it.
            fit={Mode.CPU: ModeFit(9000, viable=False, speed_hint="too slow on a processor"),
                Mode.GPU: ModeFit(9000)}),),
    ),
)
