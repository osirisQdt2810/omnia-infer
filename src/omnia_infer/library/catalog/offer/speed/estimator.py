"""How fast a text model runs HERE, before it is downloaded (1.1, D40): a roofline estimate from
the device's vendor figures and the model's bytes per token, corrected by what calibration
measured on this machine.

    SpeedEstimate   decode and prompt tokens a second, and whether estimated or measured
    Roofline        the arithmetic (pure): decode is memory-bound, a prompt compute-bound
    SpeedEstimator  a variant x mode x this machine -> a SpeedEstimate (None where it cannot say)

The formula (Williams, Waterman and Patterson's roofline, 2009)::

    bytes_per_token = weights_bytes x active_fraction + kv_bytes_per_token x 1024
    decode_tps      = efficiency x bandwidth / bytes_per_token
    offloaded       : 1 / (gpu_bytes / (eff_gpu x bw_gpu) + cpu_bytes / (eff_cpu x bw_cpu))
    prompt_tps      = efficiency x fp16_flops / (2 x active_params)

``efficiency`` is what calibration measured for (engine, mode, device), else the backend's
prior (:attr:`SpeedEstimator.PRIORS`). The calibration is injected as a callable: the catalog
(L2) never reads the install state (L3).
"""

from __future__ import annotations

import dataclasses
from types import MappingProxyType
from typing import TYPE_CHECKING, Callable, ClassVar, Mapping, Optional

from omnia_infer.client.schemas.values import Mode
from omnia_infer.library.catalog.offer.speed.hardware import DeviceSpeed, HardwareTable

if TYPE_CHECKING:
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.library.catalog.models import ModelVariant

#: What a calibration lookup is: ``(engine, mode, device) -> efficiency``, None when none.
Calibrated = Callable[[str, str, str], Optional[float]]


@dataclasses.dataclass(frozen=True)
class SpeedEstimate:
    #: Decoded tokens a second, one request at a time.
    tokens_per_second: float
    #: Prompt tokens a second (a 1,000-token prompt's wait is 1000 / this); 0 when unknown.
    prompt_tokens_per_second: float = 0.0
    #: ``estimated`` (the backend's prior efficiency) or ``measured`` (calibrated here).
    source: str = "estimated"


class Roofline:
    """The arithmetic, in bytes, GB/s and TFLOPS; a missing figure gives 0."""

    #: The context an estimate assumes: its KV is read once a token.
    CONTEXT_TOKENS: ClassVar[int] = 1024

    @classmethod
    def bytes_per_token(cls, weights_bytes: float, active_fraction: float,
                        kv_bytes_per_token: float) -> float:
        return weights_bytes * active_fraction + kv_bytes_per_token * cls.CONTEXT_TOKENS

    @staticmethod
    def decode(bytes_per_token: float, bandwidth_gbps: float, efficiency: float) -> float:
        if bytes_per_token <= 0 or bandwidth_gbps <= 0 or efficiency <= 0:
            return 0.0
        return efficiency * bandwidth_gbps * 1e9 / bytes_per_token

    @staticmethod
    def offloaded(w_gpu: float, w_cpu: float, gpu: DeviceSpeed, cpu: DeviceSpeed,
                  eta_gpu: float, eta_cpu: float) -> float:
        """A token's ``w_gpu`` bytes read on the GPU, then its ``w_cpu`` in system RAM."""
        seconds = 0.0
        for size, speed, eta in ((w_gpu, gpu, eta_gpu), (w_cpu, cpu, eta_cpu)):
            if size <= 0:
                continue
            if speed.bandwidth_gbps <= 0 or eta <= 0:
                return 0.0
            seconds += size / (eta * speed.bandwidth_gbps * 1e9)
        return 1.0 / seconds if seconds > 0 else 0.0

    @staticmethod
    def prefill(active_params_b: float, tflops: float, efficiency: float) -> float:
        if active_params_b <= 0 or tflops <= 0 or efficiency <= 0:
            return 0.0
        return efficiency * tflops * 1e12 / (2 * active_params_b * 1e9)


class SpeedEstimator:
    #: ``<engine>:<accelerator>`` (``cpu`` for CPU mode) -> the share of peak bandwidth a decode
    #: sustains, before calibration. Derived in D40 from llama.cpp's public scoreboards (Llama
    #: 2 7B Q4_0, tg128): Apple silicon's median is 0.70 (discussion 4167), NVIDIA's about
    #: 0.65 (discussion 15013); the rest are llmfit's default (0.55) or below it.
    PRIORS: ClassVar[Mapping[str, float]] = MappingProxyType({
        "llamacpp:metal": 0.70, "llamacpp:cuda": 0.65, "llamacpp:rocm": 0.55,
        "llamacpp:vulkan": 0.50, "llamacpp:cpu": 0.55, "mlx:metal": 0.70, "vllm:cuda": 0.60,
        # vllm-metal: MLX's, times its one-stream ratio to MLX on an M4 (1.11x, D42), rounded
        # down.
        "vllm_metal:metal": 0.75,
    })
    #: Any other backend's.
    DEFAULT_PRIOR: ClassVar[float] = 0.50
    #: A prompt's share of peak FP16 throughput (the same scoreboards' pp512: 0.49-0.57).
    PREFILL_EFFICIENCY: ClassVar[float] = 0.50
    #: Below this, a text model is "too slow here".
    VIABLE_TOKENS_PER_SECOND: ClassVar[float] = 5.0
    #: Anchors a calibrated efficiency on a device with no row (a Vulkan GPU): what it measured
    #: is kept as a share of this, so it estimates again; never used uncalibrated.
    NOMINAL: ClassVar[DeviceSpeed] = DeviceSpeed(100.0, 0.0, "nominal")

    def __init__(self, table: Optional[HardwareTable] = None,
                 calibrated: Optional[Calibrated] = None) -> None:
        self.table = table or HardwareTable()
        self._calibrated = calibrated or (lambda _engine, _mode, _device: None)

    # --- what an estimate is keyed by ---------------------------------------------------------
    @staticmethod
    def backend(engine: str, mode: Mode, env: "Environment") -> str:
        return f"{engine}:{'cpu' if mode is Mode.CPU else env.platform.accelerator}"

    @staticmethod
    def _gpu_name(env: "Environment", device_id: Optional[str]) -> str:
        if device_id is not None and device_id in env.device_names:
            return env.device_names[device_id]
        return next(iter(env.device_names.values()), "")

    def device_key(self, mode: Mode, env: "Environment",
                   device_id: Optional[str] = None) -> str:
        """The device a calibration is recorded against: its name in lower-case words
        (``nvidia geforce rtx 3060``), or ``cpu`` and the processor's."""
        if mode is Mode.GPU:
            name = self._gpu_name(env, device_id)
        else:
            chip = "" if env.memory.kind != "unified" else self._gpu_name(env, None)
            name = "cpu " + (chip or env.cpu_name)
        return " ".join(HardwareTable.words(name)) or mode.value

    # --- the estimate ---------------------------------------------------------------------------
    def ideal(self, variant: "ModelVariant", mode: Mode, env: "Environment",
              device_id: Optional[str] = None) -> Optional[float]:
        """Decode tokens a second at efficiency 1: what calibration divides a measured rate
        by. A device with no row is anchored on :attr:`NOMINAL`. None with no ``cost``."""
        return self._decode(variant, mode, env, device_id, efficiency=1.0, cpu_efficiency=1.0,
                            nominal=True)

    def estimate(self, variant: "ModelVariant", mode: Mode, env: "Environment",
                 device_id: Optional[str] = None) -> Optional[SpeedEstimate]:
        """None where it cannot say: no ``cost`` (a kind with none), no weights size, or a
        device with no row that was never calibrated (never "too slow" on no evidence)."""
        if variant.cost is None:
            return None
        backend = self.backend(variant.engine, mode, env)
        measured = self._calibrated(variant.engine, mode.value,
                                    self.device_key(mode, env, device_id))
        efficiency = measured if measured is not None else self.PRIORS.get(
            backend, self.DEFAULT_PRIOR)
        cpu_prior = self.PRIORS.get(self.backend(variant.engine, Mode.CPU, env),
                                    self.DEFAULT_PRIOR)
        tps = self._decode(variant, mode, env, device_id, efficiency=efficiency,
                           cpu_efficiency=cpu_prior, nominal=measured is not None)
        if tps is None:
            return None
        speed = self._speed(mode, env, device_id) or self.NOMINAL
        prompt = Roofline.prefill(variant.cost.active_params_b, speed.fp16_tflops,
                                  self.PREFILL_EFFICIENCY)
        return SpeedEstimate(round(tps, 1), round(prompt),
                             "measured" if measured is not None else "estimated")

    def viable(self, estimate: SpeedEstimate) -> bool:
        return estimate.tokens_per_second >= self.VIABLE_TOKENS_PER_SECOND

    def _speed(self, mode: Mode, env: "Environment",
               device_id: Optional[str]) -> Optional[DeviceSpeed]:
        if mode is Mode.CPU:
            return self.table.cpu_speed(env)
        return self.table.speed_of(self._gpu_name(env, device_id))

    def _decode(self, variant: "ModelVariant", mode: Mode, env: "Environment",
                device_id: Optional[str], *, efficiency: float, cpu_efficiency: float,
                nominal: bool) -> Optional[float]:
        """``cpu_efficiency``: the share of system RAM's bandwidth an offloaded part reads."""
        cost = variant.cost
        if cost is None or variant.size <= 0:
            return None
        speed = self._speed(mode, env, device_id)
        if speed is None:
            if not nominal:
                return None
            speed = self.NOMINAL
        weights = variant.size * cost.active_fraction
        kv = cost.kv_bytes_per_token * Roofline.CONTEXT_TOKENS
        memory = self._gpu_memory_bytes(mode, env, device_id)
        if memory is not None and variant.size + kv > memory:
            # The weights beyond the card's memory stay in system RAM (llama.cpp's offload);
            # a token reads its active share of each part where that part is.
            on_gpu = max(0.0, memory - kv) / variant.size
            return Roofline.offloaded(weights * on_gpu + kv, weights * (1 - on_gpu), speed,
                                      self.table.cpu_speed(env), efficiency, cpu_efficiency)
        return Roofline.decode(weights + kv, speed.bandwidth_gbps, efficiency)

    @staticmethod
    def _gpu_memory_bytes(mode: Mode, env: "Environment",
                          device_id: Optional[str]) -> Optional[float]:
        """A discrete GPU's memory, in bytes; None for the CPU, unified memory, or a card
        whose memory is unknown."""
        if mode is Mode.CPU or env.memory.kind == "unified":
            return None
        budgets = env.memory.device_budget_mib
        mib = (budgets.get(device_id) if device_id is not None
               else next(iter(budgets.values()), None))
        return mib * 1024 * 1024 if mib else None
