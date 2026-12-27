"""``Roofline`` and ``SpeedEstimator`` (1.1, D40): the arithmetic against hand-computed values
(not the hardware), the offload split, a mixture of experts' active share, a calibration in place
of the prior, and no estimate where nothing is known."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.library.catalog import ModelCatalog
from omnia_infer.library.catalog.models import ModelCost, ModelVariant, PinnedAsset
from omnia_infer.library.catalog.offer import Roofline, SpeedEstimate, SpeedEstimator
from omnia_infer.library.catalog.offer.speed.hardware import DeviceSpeed

CATALOG = ModelCatalog()
QWEN_4B = next(v for v in CATALOG.get("qwen3-4b-instruct-2507-q4_k_m").variants
               if v.engine == "llamacpp")
GEMMA = CATALOG.get("gemma-4-26b-a4b-it").variants[0]
DENSE = ModelCost()

MAC = Environment(Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384),
                  device_names={"apple:0": "Apple M4"}, cpu_name="arm")
PC = Environment(Platform("windows", "x86_64", "cuda"),
                 MemoryModel("discrete", 32768, {"nvidia:0": 12288}),
                 device_names={"nvidia:0": "NVIDIA GeForce RTX 3060"}, cpu_name="Intel64")
VULKAN = Environment(Platform("linux", "x86_64", "vulkan"),
                     MemoryModel("discrete", 32768, {"vulkan:0": None}),
                     device_names={"vulkan:0": "Vulkan GPU"}, cpu_name="x86_64")


def _variant(size: int, cost: ModelCost = DENSE, engine: str = "llamacpp") -> ModelVariant:
    return ModelVariant(engine=engine, modes=(Mode.CPU, Mode.GPU),
                        assets=(PinnedAsset("https://example.com/w.gguf", size, "0" * 64),),
                        cost=cost)


def test_qwen3_4b_on_an_m4_at_0_7_is_about_30_tokens_a_second():
    # 2,497,281,120 bytes of weights + 36 x 8 x 128 x 4 bytes x 1024 of KV = 2,648,276,064.
    assert Roofline.bytes_per_token(2_497_281_120, 1.0, 147_456) == 2_648_276_064
    assert Roofline.decode(2_648_276_064, 120.0, 0.7) == pytest.approx(31.718, abs=1e-3)
    estimate = SpeedEstimator().estimate(QWEN_4B, Mode.GPU, MAC)
    assert estimate == SpeedEstimate(31.7, 0, "estimated")


def test_decode_and_prefill_are_zero_for_a_missing_figure():
    assert Roofline.decode(0, 120.0, 0.7) == 0.0
    assert Roofline.decode(1e9, 0.0, 0.7) == 0.0
    assert Roofline.prefill(4.0, 0.0, 0.5) == 0.0
    assert Roofline.prefill(4.0, 51.0, 0.5) == pytest.approx(3187.5)


def test_the_offload_split_adds_each_part_s_time():
    gpu, cpu = DeviceSpeed(360.0), DeviceSpeed(40.0)
    # 10 GB at 0.65 x 360 GB/s, then 2 GB at 0.55 x 40 GB/s: 0.0427 + 0.0909 s a token.
    assert Roofline.offloaded(10e9, 2e9, gpu, cpu, 0.65, 0.55) == pytest.approx(7.4826, 1e-4)
    assert Roofline.offloaded(10e9, 0, gpu, cpu, 0.65, 0.55) == pytest.approx(23.4)
    assert Roofline.offloaded(10e9, 2e9, gpu, DeviceSpeed(0.0), 0.65, 0.55) == 0.0
    assert Roofline.offloaded(0, 0, gpu, cpu, 0.65, 0.55) == 0.0


def test_a_model_larger_than_the_card_is_offloaded():
    big = _variant(20_000_000_000, ModelCost(kv_bytes_per_token=0))
    card = 12288 * 1024 * 1024
    expected = Roofline.offloaded(card, 20e9 - card, DeviceSpeed(360.0), DeviceSpeed(40.0),
                                  0.65, 0.55)
    assert SpeedEstimator().estimate(big, Mode.GPU, PC).tokens_per_second == round(expected, 1)


def test_a_mixture_of_experts_reads_its_active_share():
    weights = GEMMA.size * 3.8 / 25.2
    kv = GEMMA.cost.kv_bytes_per_token * 1024
    cpu = SpeedEstimator().estimate(GEMMA, Mode.CPU, PC)
    assert cpu.tokens_per_second == round(Roofline.decode(weights + kv, 40.0, 0.55), 1)
    assert cpu.tokens_per_second > SpeedEstimator.VIABLE_TOKENS_PER_SECOND


def test_a_calibration_replaces_the_prior():
    seen = []

    def calibrated(engine, mode, device):
        seen.append((engine, mode, device))
        return 0.5

    estimate = SpeedEstimator(calibrated=calibrated).estimate(QWEN_4B, Mode.GPU, MAC)
    assert estimate.source == "measured"
    assert estimate.tokens_per_second == round(0.5 * 120e9 / 2_648_276_064, 1)
    assert seen == [("llamacpp", "gpu", "apple m4")]


def test_an_unknown_device_has_no_estimate_until_calibrated():
    assert SpeedEstimator().estimate(QWEN_4B, Mode.GPU, VULKAN) is None
    calibrated = SpeedEstimator(calibrated=lambda *_: 0.8).estimate(QWEN_4B, Mode.GPU, VULKAN)
    assert calibrated.tokens_per_second == round(0.8 * 100e9 / 2_648_276_064, 1)
    assert SpeedEstimator().ideal(QWEN_4B, Mode.GPU, VULKAN) == pytest.approx(
        100e9 / 2_648_276_064)


def test_a_variant_without_cost_or_weights_has_none():
    whisper = CATALOG.get("whisper-small.en").variants[0]
    assert SpeedEstimator().estimate(whisper, Mode.CPU, PC) is None
    assert SpeedEstimator().ideal(whisper, Mode.CPU, PC) is None
    assert SpeedEstimator().estimate(_variant(0), Mode.CPU, PC) is None


def test_the_prompt_speed_comes_from_the_card_s_fp16_figure():
    estimate = SpeedEstimator().estimate(QWEN_4B, Mode.GPU, PC)
    assert estimate.prompt_tokens_per_second == 3188  # 0.5 x 51 TFLOPS / (2 x 4e9)
    assert SpeedEstimator().estimate(QWEN_4B, Mode.CPU, PC).prompt_tokens_per_second == 0


@pytest.mark.parametrize("engine, mode, env, prior", [
    ("llamacpp", Mode.GPU, MAC, 0.70), ("llamacpp", Mode.GPU, PC, 0.65),
    ("llamacpp", Mode.CPU, PC, 0.55), ("mlx", Mode.GPU, MAC, 0.70),
    ("somewhere", Mode.GPU, PC, SpeedEstimator.DEFAULT_PRIOR),
])
def test_each_backend_s_prior(engine, mode, env, prior):
    estimator = SpeedEstimator()
    variant = _variant(1_000_000_000, engine=engine)
    ideal = estimator.ideal(variant, mode, env)
    assert estimator.estimate(variant, mode, env).tokens_per_second == round(prior * ideal, 1)


def test_device_keys_name_the_hardware():
    estimator = SpeedEstimator()
    assert estimator.device_key(Mode.GPU, PC) == "nvidia geforce rtx 3060"
    assert estimator.device_key(Mode.GPU, PC, "nvidia:0") == "nvidia geforce rtx 3060"
    assert estimator.device_key(Mode.CPU, PC) == "cpu intel64"
    assert estimator.device_key(Mode.CPU, MAC) == "cpu apple m4"
    bare = Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("discrete", 8192))
    assert estimator.device_key(Mode.GPU, bare) == "gpu"
    assert estimator.device_key(Mode.CPU, bare) == "cpu"


def test_viable_is_five_tokens_a_second():
    estimator = SpeedEstimator()
    assert estimator.viable(SpeedEstimate(5.0)) and not estimator.viable(SpeedEstimate(4.9))
