"""Image generation: SDXL-Turbo. Pinned the same way the GGUF text models are (§7): only the
fp16 safetensors variant ``ImagePipeline`` actually loads (``variant="fp16"``), never the fp32
duplicates or the ONNX split pipeline the worker never asks for."""

from __future__ import annotations

from omnia_infer_client.schemas.common import Kind, Mode

from omnia_infer.catalog.model_spec import ModelSpec
from omnia_infer.catalog.model_variant import ModeFit, ModelVariant
from omnia_infer.catalog.pinned_asset import PinnedAsset
from omnia_infer.devices.machine import PlatformPattern

#: stabilityai/sdxl-turbo, pinned at its current HEAD commit (§7: read from the HF API, not
#: invented). The 18 files ``AutoPipelineForText2Image.from_pretrained(..., variant="fp16")``
#: reads: ``model_index.json``, every component's config/tokenizer/scheduler file, and only
#: the ``*.fp16.safetensors`` weights (never the fp32 ``diffusion_pytorch_model.safetensors``/
#: ``model.safetensors``, nor the ``vae_encoder``/``vae_decoder``/``*.onnx`` ONNX pipeline,
#: which ``model_index.json`` does not even name).
_SDXL_TURBO_REVISION = "71153311d3dbb46851df1931d3ca6e939de83304"
_SDXL_TURBO_FILES: tuple[tuple[str, int, str], ...] = (
    ("model_index.json", 685, "c3c2f99e3e94b5940bb072f7cf66858ab05d115dc5899b3cb36a7781e91769e0"),
    ("scheduler/scheduler_config.json", 459,
    "13847eb34084bc56e9f8b10f84d2c650cf8cb00016b2530429af0b894d4e1aa2"),
    ("text_encoder/config.json", 565,
    "f73737aca344421ae12c5302aad65570218d4911872ac2e656d685a23bee270a"),
    ("text_encoder/model.fp16.safetensors", 246144152,
    "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd"),
    ("text_encoder_2/config.json", 575,
    "d798a4e0dea19feb3e4f17d311e02507055ce3ee81d015a43123517433f2a7ef"),
    ("text_encoder_2/model.fp16.safetensors", 1389382176,
    "ec310df2af79c318e24d20511b601a591ca8cd4f1fce1d8dff822a356bcdb1f4"),
    ("tokenizer/merges.txt", 524619,
    "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"),
    ("tokenizer/special_tokens_map.json", 586,
    "6a757fc443f84ad1def3b893aac3858178f2a1513e3cf97b35ff131b5d88edd5"),
    ("tokenizer/tokenizer_config.json", 704,
    "7eb36a76a02551ce8583dbee08d062e672997a5fe1db82ebc642d88c7e79cc96"),
    ("tokenizer/vocab.json", 1059962,
    "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349"),
    ("tokenizer_2/merges.txt", 524619,
    "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"),
    ("tokenizer_2/special_tokens_map.json", 460,
    "f118ab3a983206e4f32583448de6bd6aae4ee21869135cef1f5848a753cdaab6"),
    ("tokenizer_2/tokenizer_config.json", 855,
    "516314ccab66918d7cb647480ac27abd3520d14e1e5825aac99f50c851c16071"),
    ("tokenizer_2/vocab.json", 1059962,
    "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349"),
    ("unet/config.json", 1776,
    "6ae877bd8daca6088f44c6251e07d7e252da53ace0d5895a0c6cbcbd5c132cb4"),
    ("unet/diffusion_pytorch_model.fp16.safetensors", 5135149760,
    "48fa46161a745f48d4054df3fe13804ee255486bca893403b60373c188fd1bdb"),
    ("vae/config.json", 607, "85a181424a5fd0cc292e44e467be66a5263976eee1baf36d208133f9d49d4269"),
    ("vae/diffusion_pytorch_model.fp16.safetensors", 167335342,
    "02ee4bd18e5d16e7fe5fc5b85b4aefa2cba6db28897f674226c9d6ddd2f34f06"),
)

IMAGE_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="sdxl-turbo", kind=Kind.IMAGE, name="SDXL Turbo", licence="OpenRAIL++",
        variants=(ModelVariant(
            engine="diffusers", modes=(Mode.CPU, Mode.GPU),
            platforms=(PlatformPattern.ANY,),
            assets=tuple(PinnedAsset.huggingface("stabilityai/sdxl-turbo", _SDXL_TURBO_REVISION,
                                                path, size, sha256)
                        for path, size, sha256 in _SDXL_TURBO_FILES),
            # Needs ~9 GB without CPU offload (§2.4's planning value). The CPU figure is never
            # offered — DiffusersEngine's CPU build is declared not viable — but
            # AvailabilityResolver still needs it to report "too slow" rather than hiding it.
            fit={Mode.CPU: ModeFit(9000, viable=False, speed_hint="too slow on a processor"),
                Mode.GPU: ModeFit(9000)}),),
    ),
)
