"""Image generation: SDXL-Turbo. Like the vLLM text variant, a diffusers pipeline is a
``from_pretrained()`` snapshot HF/diffusers fetches and verifies itself — no PinnedAsset here;
its download size is a planning estimate (to be measured, §2.4's "to measure" column)."""

from __future__ import annotations

from omnia_infer_client.schemas.common import Kind, Mode

from omnia_infer.catalog.model_spec import ModelSpec
from omnia_infer.catalog.model_variant import ModeFit, ModelVariant
from omnia_infer.environment import PlatformPattern

IMAGE_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="sdxl-turbo", kind=Kind.IMAGE, name="SDXL Turbo", licence="OpenRAIL++",
        variants=(ModelVariant(
            engine="diffusers", modes=(Mode.CPU, Mode.GPU),
            platforms=(PlatformPattern.ANY,),
            # Distilled to 4 steps; needs ~9 GB without CPU offload (§2.4's planning value, to
            # be measured). The CPU figure is never offered — DiffusersEngine's CPU build is
            # declared not viable — but AvailabilityResolver still needs it to report "too slow"
            # rather than hiding it.
            fit={Mode.CPU: ModeFit(9000, viable=False, speed_hint="too slow on a processor"),
                Mode.GPU: ModeFit(9000)},
            options={"model": "stabilityai/sdxl-turbo"}),),
    ),
)
