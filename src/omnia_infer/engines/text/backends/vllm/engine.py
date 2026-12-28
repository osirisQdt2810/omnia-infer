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

An operator's ``[context."<model id>"]`` maps onto vLLM's own flags, ``kv_cache_type`` ``q8_0`` onto
``--kv-cache-dtype fp8``; ``q4_0`` has no vLLM equivalent and is refused. Its launch records what it
really holds of the card, ``utilization × total`` (``WorkerLaunch.device_mib``), so placement counts
its preallocation, not its declared weights.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.admission.refusals import InsufficientMemory
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.contracts.kv.source import EngineKvEvents
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.process.loopback_port import LoopbackPort
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.text.backends.vllm.options import VllmOptions
from omnia_infer.engines.text.vllm_server.base import VllmServerEngine

if TYPE_CHECKING:
    from omnia_infer.core.devices import Device
    from omnia_infer.core.home.tables import ContextSettings
    from omnia_infer.engines.launch import EngineEnv, ServedModel

#: ``[context] kv_cache_type`` -> ``--kv-cache-dtype``; f16 is vLLM's own default (none passed).
_KV_CACHE_DTYPES = {"f16": "", "q8_0": "fp8"}


@register_engine("vllm")
class VllmEngine(VllmServerEngine):
    label: ClassVar[str] = "vLLM"
    Options = VllmOptions
    #: vLLM's own default on most cards.
    default_max_num_seqs: ClassVar[int] = 256
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.GPU, "vllm", accelerator="cuda", python=((3, 12), (3, 13)),
                             download_mib=4200,
                             pattern=PlatformPattern("linux", "x86_64", "cuda")),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        options = self.check_options(model)
        utilization = self.utilization(options, model, device)
        kv_dtype = _KV_CACHE_DTYPES.get(model.kv_cache_type, "")
        kv_events = (EngineKvEvents(f"tcp://127.0.0.1:{LoopbackPort.any_free(besides=(port,))}",
                                    "vllm", "", "/tokenize")
                     if self.publishes_kv_events(model) else None)
        argv = self.command(
            model, env, port,
            *(("--kv-cache-dtype", kv_dtype) if kv_dtype else ()),
            "--gpu-memory-utilization", str(utilization),
            "--tensor-parallel-size", "1",  # one device, always (the gateway's promise)
            *(("--cpu-offload-gb", str(options.cpu_offload_gb))
              if options.cpu_offload_gb > 0 else ()),
            *(self._kv_flags(kv_events) if kv_events is not None else ()),
            *(("--kv-offloading-size", f"{options.kv_cpu_gib:g}", "--kv-offloading-backend",
               "native") if options.kv_cpu_gib > 0 else ()))
        held = math.ceil(utilization * device.memory_total_mib) if device.memory_known else 0
        return WorkerLaunch(argv=argv, env=self.hub_env(model, env), device_mib=held,
                            kv_events=kv_events, host_mib=math.ceil(options.kv_cpu_gib * 1024))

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
