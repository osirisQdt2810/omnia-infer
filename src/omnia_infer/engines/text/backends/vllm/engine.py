"""vLLM: Linux CUDA only, serving catalog *variants* rather than models of its own (D6, §2.5).

vLLM preallocates ``gpu_memory_utilization`` of the WHOLE card and refuses to start when that
much is not free. On a shared card the configured share (0.9 of 24 GiB, ~21 GiB) is often more
than is free, so each launch asks for at most what the chosen device has free right now, less a
margin (``VllmEngine.utilization``; ``memory_margin_gib``, 2 GiB unless ``[engines.vllm]`` or the
model's own options say otherwise), and refuses with ``InsufficientMemory`` when even that is
below what the model needs.

Verify on a real GPU host before the catalog prefers it over llama.cpp for a shared model
(§2.4): ``gpu_memory_utilization`` under the "one free device" rule, and the wheels on glibc
2.35 (noted; not verifiable in CI without a GPU).

An operator's ``[context."<model id>"]`` maps onto vLLM's own flags: ``ctx_size`` is
``--max-model-len`` (each request's window: vLLM pages its cache, so no request is held to a
share), ``parallel`` is ``--max-num-seqs``, and ``kv_cache_type`` ``q8_0`` is ``--kv-cache-dtype
fp8``; ``q4_0`` has no vLLM equivalent and is refused.

It batches continuously: ``--max-num-seqs`` is always passed (``parallel``, else the one in its
arguments, else :data:`DEFAULT_MAX_NUM_SEQS`), so the gateway admits exactly what the engine
batches. Its launch records what it really holds of the card, ``utilization × total``
(``WorkerLaunch.device_mib``), so placement counts its preallocation, not its declared weights.

Holds: ``VllmOptions``, ``VllmEngine``.
"""

from __future__ import annotations

import dataclasses
import json
import math
from typing import TYPE_CHECKING, ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.gauges import EngineGauges
from omnia_infer.core.contracts.engine.launch import InsufficientMemory, WorkerLaunch
from omnia_infer.core.contracts.kv.source import EngineKvEvents
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.process.loopback_port import LoopbackPort
from omnia_infer.engines.base import Batching, register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.builds.requirements import (
    InstallPlan,
    PipLockRequirement,
    PythonRequirement,
)
from omnia_infer.engines.text.base import TextEngine

if TYPE_CHECKING:
    from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
    from omnia_infer.core.devices import Device
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.core.home.tables import ContextSettings

#: vllm's checked-in lock is resolved for exactly this interpreter (its own ``uv pip compile
#: --python-version 3.12``): a gateway running any other Python must get a provisioned 3.12
#: instead of handing its own interpreter to pip (§2.6's "no_lock_for_platform" is for a
#: missing lock, never a pip exit code 1 on a mismatched one).
_PYTHON_RANGE = PythonRequirement((3, 12), (3, 13))
#: What a launch leaves free on its device beyond vLLM's own share, unless configured: the CUDA
#: context, and whatever another process allocates between the probe's reading and vLLM's own
#: check.
MARGIN_GIB = 2.0
#: ``[context] kv_cache_type`` -> ``--kv-cache-dtype``; f16 is vLLM's own default (none passed).
_KV_CACHE_DTYPES = {"f16": "", "q8_0": "fp8"}
#: ``--max-num-seqs`` unless ``parallel`` or its arguments say otherwise (vLLM's own default on
#: most cards).
DEFAULT_MAX_NUM_SEQS = 256


def _plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "vllm", env.platform.os, env.platform.arch, env.platform.accelerator,
        download_mib=4200)))


@dataclasses.dataclass(frozen=True)
class VllmOptions:
    #: A catalog pick's local weights directory (``catalog_options``, below) or a hand config's
    #: own HF repo id (self-fetched by vLLM, unmanaged, §7).
    model: str
    #: vLLM PREALLOCATES this share of the card; keep headroom on a shared GPU.
    gpu_memory_utilization: float = 0.9
    max_model_len: int = 4096
    extra_args: tuple[str, ...] = ()
    #: Set only by ``WorkerPoolFactory`` for a catalog pick, never by hand (``catalog_options``):
    #: ``model`` is already the weights ``FetchWeightsStep`` wrote, so the worker is forced
    #: offline instead of re-resolving it through the hub on every launch.
    offline: bool = False
    #: What a launch leaves free beyond vLLM's share (``[engines.vllm] memory_margin_gib``).
    memory_margin_gib: float = MARGIN_GIB
    #: GiB of the weights kept in system RAM (``--cpu-offload-gb``); set by placement's bounded
    #: offload, 0 otherwise.
    cpu_offload_gb: float = 0.0
    #: Publish its prefix cache's KV events and report cached prompt tokens, for precise
    #: routing (D25): off unless ``[engines.vllm] kv_events = true`` (or the model's own
    #: options), and then only for a model that may run more than one replica.
    kv_events: bool = False
    #: GiB of system RAM for a CPU tier of its KV cache (vLLM's native offloading,
    #: ``--kv-offloading-size``); 0: none. The launch says it as ``host_mib``.
    kv_cpu_gib: float = 0.0
    #: With ``kv_events``: the routing process tokenises this model's prompts itself, with its
    #: own tokenizer and template (D31; the ``[kv]`` extra); False leaves it to the engine's
    #: ``/tokenize`` (0.18's way). The launch is the same either way.
    local_tokenizer: bool = True

    def __post_init__(self) -> None:
        if self.kv_cpu_gib < 0:
            raise ValueError(f"kv_cpu_gib must be 0 or more, not {self.kv_cpu_gib}")
        if self.memory_margin_gib < 0:
            raise ValueError(f"memory_margin_gib must be 0 or more, not {self.memory_margin_gib}")

    @property
    def margin_mib(self) -> int:
        return math.ceil(self.memory_margin_gib * 1024)


@register_engine("vllm")
class VllmEngine(TextEngine):
    label: ClassVar[str] = "vLLM"
    Options = VllmOptions
    batching: ClassVar[Batching] = Batching.CONTINUOUS
    #: Its Prometheus gauges; KV usage under V1's name, else V0's.
    gauges: ClassVar[EngineGauges] = EngineGauges.prometheus(
        running=("vllm:num_requests_running",), waiting=("vllm:num_requests_waiting",),
        kv_usage=("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"))

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.GPU, _plan, PlatformPattern("linux", "x86_64", "cuda")),
    )
    #: ``--max-num-seqs`` when neither ``parallel`` nor its arguments say.
    default_max_num_seqs: ClassVar[int] = DEFAULT_MAX_NUM_SEQS

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        options = self.check_options(model)
        utilization = self.utilization(options, model, device)
        kv_dtype = _KV_CACHE_DTYPES.get(model.kv_cache_type, "")
        kv_events = (EngineKvEvents(f"tcp://127.0.0.1:{LoopbackPort.any_free(besides=(port,))}",
                                    "vllm", "", "/tokenize")
                     if self.publishes_kv_events(model) else None)
        # ``python -m``, never the ``vllm`` console script: pip writes that script's shebang
        # with the staging venv's path, which is gone once the env is renamed into place.
        argv = (str(env.python), "-m", "vllm.entrypoints.cli.main", "serve", options.model,
               "--host", "127.0.0.1", "--port", str(port), "--served-model-name", model.id,
               "--max-model-len", str(model.ctx_size or options.max_model_len),
               "--max-num-seqs", str(self.sequence_limit(model)),
               *(("--kv-cache-dtype", kv_dtype) if kv_dtype else ()),
               "--gpu-memory-utilization", str(utilization),
               "--tensor-parallel-size", "1",  # one device, always (the gateway's promise)
               *(("--cpu-offload-gb", str(options.cpu_offload_gb))
                 if options.cpu_offload_gb > 0 else ()),
               *(self._kv_flags(kv_events) if kv_events is not None else ()),
               *(("--kv-offloading-size", f"{options.kv_cpu_gib:g}", "--kv-offloading-backend",
                  "native") if options.kv_cpu_gib > 0 else ()),
               *model.server_args, *options.extra_args)
        # Only a catalog pick (``offline``) gets an HF_HUB_CACHE of ours: a hand config's own
        # HF repo id self-fetches exactly as before, into whatever cache (or none) the
        # gateway's own environment already names — never overridden here.
        launch_env = {}
        if options.offline:
            launch_env["HF_HUB_CACHE"] = str(env.model_cache / "huggingface" / "hub")
            launch_env["HF_HUB_OFFLINE"] = "1"
            launch_env["TRANSFORMERS_OFFLINE"] = "1"
        held = math.ceil(utilization * device.memory_total_mib) if device.memory_known else 0
        return WorkerLaunch(argv=argv, env=launch_env, device_mib=held, kv_events=kv_events,
                            host_mib=math.ceil(options.kv_cpu_gib * 1024))

    @staticmethod
    def _kv_flags(source: EngineKvEvents) -> tuple[str, ...]:
        """Its prefix cache on, cached tokens in each reply's usage, and its KV events published
        to ``source``'s loopback endpoint (vLLM connects there: it binds only a wildcard)."""
        config = {"enable_kv_cache_events": True, "publisher": "zmq",
                  "endpoint": source.endpoint, "topic": source.topic}
        return ("--enable-prefix-caching", "--enable-prompt-tokens-details",
                "--kv-events-config", json.dumps(config, separators=(",", ":")))

    def publishes_kv_events(self, model: "ServedModel") -> bool:
        """Where ``kv_events`` asks for them, and somebody reads them: the router of a model that
        may run as several replicas. (Its other options are checked when it is launched.)"""
        return bool(model.options.get("kv_events")) and model.max_replicas > 1

    def local_tokenizer(self, model: "ServedModel") -> str:
        here = model.options.get("local_tokenizer", True) is not False
        return str(model.options.get("model", "")) if here else ""

    def sequence_limit(self, model: "ServedModel") -> int:
        """``--max-num-seqs``: ``parallel``, else the one in its server or extra arguments
        (``--max-num-seqs N`` or ``--max-num-seqs=N``; the last one, as vLLM reads them), else
        :attr:`default_max_num_seqs`."""
        if model.parallel:
            return model.parallel
        args = (*model.server_args, *model.options.get("extra_args", ()))
        said = None
        for index, arg in enumerate(args):
            if arg == "--max-num-seqs":
                said = args[index + 1] if index + 1 < len(args) else None
            elif arg.startswith("--max-num-seqs="):
                said = arg.partition("=")[2]
        try:
            return max(1, int(said)) if said is not None else self.default_max_num_seqs
        except ValueError:
            return self.default_max_num_seqs

    @staticmethod
    def utilization(options: VllmOptions, model: "ServedModel", device: "Device") -> float:
        """The share of ``device`` vLLM may preallocate: the configured
        ``gpu_memory_utilization``, or less when the device has less free right now —
        ``(free - margin) / total``, rounded down. A device whose memory the probe cannot read
        keeps the configured share.

        Raises:
            InsufficientMemory: what is free, less the margin, is below what ``model`` needs.
        """
        configured = options.gpu_memory_utilization
        if not device.memory_known:
            return configured
        margin = options.margin_mib
        usable = device.free_mib - margin
        if usable < max(model.required_mib, 1):
            raise InsufficientMemory(
                f"{device.id} has {device.free_mib} MiB free; {model.id!r} needs "
                f"{model.required_mib} MiB plus {margin} MiB of headroom "
                "([engines.vllm] memory_margin_gib), so vLLM was not started")
        return min(configured, math.floor(usable / device.memory_total_mib * 1000) / 1000)

    def can_offload(self, model: "ServedModel") -> bool:
        return True

    def context_tokens(self, model: "ServedModel") -> int:
        """``--max-model-len``: each request's own, prompt and output together."""
        return model.ctx_size or self.check_options(model).max_model_len

    def unused_context(self, settings: "ContextSettings") -> tuple[str, ...]:
        return ()

    def _apply_context(self, model: "ServedModel", settings: "ContextSettings") -> "ServedModel":
        if settings.kv_cache_type and settings.kv_cache_type not in _KV_CACHE_DTYPES:
            raise ConfigError(f'[context."{model.id}"] kv_cache_type {settings.kv_cache_type!r} '
                              "has no vLLM equivalent: use f16 or q8_0 (fp8)")
        return self._laid_over(model, settings)

    def offloaded(self, model: "ServedModel", share: float) -> "ServedModel":
        gib = math.ceil(model.required_mib * share / 1024 * 10) / 10
        return self._with_offload(model, share, cpu_offload_gb=gib)

    def catalog_options(self, variant, mode, weights_dir) -> dict:
        return {"model": str(weights_dir), "offline": True}
