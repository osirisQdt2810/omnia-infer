"""llama.cpp's ``llama-server``: GGUF models, portable across every platform and mode.

    LlamaCppEngine   the engine, ``"llamacpp"``
    ContextOverflow  its context-overflow 400, said plainly

Pinned builds and the shared CUDA runtime (§2.4 "Download economy"): ``engines/builds/pins.py``,
generated from ``deploy/deps/manifest.toml`` (D39).

Its context: ``-c`` tokens for the whole process, shared out over ``-np`` slots (one request to a
slot), the KV cache stored as ``-ctk``/``-ctv`` say; what that cache takes is read from the GGUF's
own header (``gguf_header``, ``kv_cache``).

Holds: ``LlamaCppOptions``, ``ContextOverflow``, ``LlamaCppEngine``.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Optional

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.gauges import EngineGauges
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.devices.compatibility.checks import GlibcAtLeast
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.base import Batching, register_engine
from omnia_infer.engines.builds.pins import BINARIES, GPU_LIBS
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.builds.requirements import BinaryRequirement, InstallPlan
from omnia_infer.engines.text.backends.llamacpp.gguf_header import GgufError, GgufHeader
from omnia_infer.engines.text.backends.llamacpp.kv_cache import KvCacheLayout
from omnia_infer.engines.text.base import TextEngine

if TYPE_CHECKING:
    from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
    from omnia_infer.core.devices import Device
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.core.home.tables import ContextSettings

_MIB = 1024 * 1024
#: ``gpu_layers`` for all of them: llama.cpp clamps it to what the model has.
ALL_LAYERS = 999

# The pinned builds and cuBLAS (§2.4 "Download economy"), generated from the manifest (D39).
_MAC_ARM_CPU = BINARIES["llamacpp-macos-arm64"]
_WIN_CPU = BINARIES["llamacpp-windows-x86_64"]
_LINUX_CPU = BINARIES["llamacpp-linux-x86_64"]
_WIN_VULKAN = BINARIES["llamacpp-windows-x86_64-vulkan"]
_LINUX_VULKAN = BINARIES["llamacpp-linux-x86_64-vulkan"]
_WIN_CUDA = BINARIES["llamacpp-windows-x86_64-cuda"]
_LINUX_CUDA = BINARIES["llamacpp-linux-x86_64-cuda"]
# cuBLAS 12.8 (CTranslate2 and llama.cpp both load it; shared, §2.4).
_CUBLAS = {("linux", "x86_64"): GPU_LIBS["cublas-linux-x86_64"],
           ("windows", "x86_64"): GPU_LIBS["cublas-windows-x86_64"]}


def _plan(archive: BinaryRequirement, cuda_key: tuple[str, str] | None = None):
    def plan(_env: "Environment") -> InstallPlan:
        steps = (archive,) if cuda_key is None else (archive, _CUBLAS[cuda_key])
        return InstallPlan(steps)
    return plan


@dataclasses.dataclass(frozen=True)
class LlamaCppOptions:
    #: A local .gguf path, or — with ``hf_repo`` — the file name inside that repo.
    model: str = ""
    #: e.g. "Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M" — downloaded by llama-server itself.
    hf_repo: str = ""
    #: A ``llama-server`` for this model alone; "" for the environment's.
    binary: str = ""
    ctx_size: int = 4096
    #: Layers offloaded to the GPU (0 on CPU; a large number offloads everything, as a catalog
    #: model's are).
    gpu_layers: int = 0
    #: How many layers the model has (the catalog's, for a GGUF it pins): with it known, part of
    #: them may stay in system RAM on a GPU a little too small for all (``offloaded``).
    layers: int = 0
    extra_args: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not (self.model or self.hf_repo):
            raise ValueError('no model to serve: set hf_repo = "<repo>:<quantization>", or '
                             'model = "<path to a .gguf file>"')


class ContextOverflow:
    """llama.cpp's 400 ``exceed_context_size_error``, said plainly (0.5's
    ``ProcessEngine.clarified``): a prompt longer than the model's context comes back worded for
    llama.cpp's own developers ("try increasing it"); this says it with the numbers and what to
    change, under the same error type so nothing that reads the code changes."""

    @staticmethod
    def adapt(status: int, body: bytes) -> bytes:
        try:
            error = json.loads(body)["error"] if status == 400 else None
        except (ValueError, KeyError, TypeError):
            return body
        if not isinstance(error, dict) or error.get("type") != "exceed_context_size_error":
            return body
        prompt, ctx = error.get("n_prompt_tokens"), error.get("n_ctx")
        message = (f"the request is {prompt} tokens long; this model holds {ctx} tokens for "
                  "one request. Send less (a shorter prompt or history), or raise the model's "
                  "ctx_size in the server's config.toml ([context.\"<model id>\"])")
        return json.dumps({"error": {"message": message, "type": "exceed_context_size_error",
                                     "code": "exceed_context_size_error",
                                     "n_prompt_tokens": prompt, "n_ctx": ctx}}).encode()


@register_engine("llamacpp")
class LlamaCppEngine(TextEngine):
    label: ClassVar[str] = "llama.cpp"
    Options = LlamaCppOptions
    #: One request to a slot, ``-np`` slots (``sequence_limit``).
    batching: ClassVar[Batching] = Batching.SLOTS
    #: Its ``/slots`` list (on by default; ``/metrics`` would need ``--metrics`` in its argv).
    gauges: ClassVar[EngineGauges] = EngineGauges.slots()

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.CPU, _plan(_MAC_ARM_CPU), PlatformPattern("macos", "arm64")),
        PlatformBuild(Mode.CPU, _plan(_WIN_CPU), PlatformPattern("windows", "x86_64")),
        PlatformBuild(Mode.CPU, _plan(_LINUX_CPU), PlatformPattern("linux", "x86_64")),
        PlatformBuild(Mode.GPU, _plan(_MAC_ARM_CPU), PlatformPattern("macos", "arm64", "metal")),
        PlatformBuild(Mode.GPU, _plan(_WIN_CUDA, ("windows", "x86_64")),
                      PlatformPattern("windows", "x86_64", "cuda")),
        PlatformBuild(Mode.GPU, _plan(_LINUX_CUDA, ("linux", "x86_64")),
                      PlatformPattern("linux", "x86_64", "cuda"),
                      needs=(GlibcAtLeast("2.38"),), overridable_by="llamacpp"),
        PlatformBuild(Mode.GPU, _plan(_WIN_VULKAN), PlatformPattern("windows", "x86_64",
                                                                    "vulkan")),
        PlatformBuild(Mode.GPU, _plan(_LINUX_VULKAN), PlatformPattern("linux", "x86_64",
                                                                      "vulkan")),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        options = self.check_options(model)
        source = (["-hf", options.hf_repo, *(["-hff", options.model] if options.model else [])]
                 if options.hf_repo else ["-m", options.model])
        binary = options.binary or self._server(env)
        cache = model.kv_cache_type
        argv = (binary, *source, "--host", "127.0.0.1", "--port",
               str(port), "--alias", model.id, "-c",
               str(model.ctx_size or options.ctx_size),
               *(("-np", str(model.parallel)) if model.parallel else ()),
               *(("-ctk", cache, "-ctv", cache) if cache else ()),
               "-ngl", str(0 if device.backend == "cpu" else options.gpu_layers),
               *model.server_args, *options.extra_args)
        return WorkerLaunch(argv=tuple(argv),
                           env={"LLAMA_CACHE": str(env.model_cache / "llama.cpp")},
                           library_dirs=env.library_dirs)

    @staticmethod
    def _server(env: "EngineEnv") -> str:
        """The ``llama-server`` of ``env``: an operator's own, or the one the install unpacked.

        Raises:
            ConfigError: no build of it was installed for this machine and mode.
        """
        if env.binary is None:
            raise ConfigError("no llama.cpp build is installed for this machine: prepare the "
                              "model's engine, or set [devices.operator_binaries] llamacpp")
        return str(env.binary)

    def can_offload(self, model: "ServedModel") -> bool:
        return int(model.options.get("layers") or 0) > 0

    def offloaded(self, model: "ServedModel", share: float) -> "ServedModel":
        """Keep the last ``share`` of its layers in system RAM: ``-ngl`` takes the rest."""
        layers = int(model.options["layers"])
        return self._with_offload(model, share, gpu_layers=math.floor(layers * (1.0 - share)))

    def sequence_limit(self, model: "ServedModel") -> int:
        """Its slots: ``parallel``, else an ``-np`` in its server or extra arguments, else 1."""
        return self._parallel(model, (*model.server_args, *model.options.get("extra_args", ())))

    def context_tokens(self, model: "ServedModel") -> int:
        """``-c`` shared out over the parallel slots: llama-server gives each of ``-np``'s slots
        an equal part, and one request runs in one slot (Gemma's 16384 over two is 8192). A
        unified KV cache (``-kvu``) lets one request use it whole."""
        options = self.check_options(model)
        args = (*model.server_args, *options.extra_args)
        slots = 1 if self._unified(args) else self._parallel(model, args)
        return (model.ctx_size or options.ctx_size) // slots

    def unused_context(self, settings: "ContextSettings") -> tuple[str, ...]:
        return ()

    def trained_context(self, model: "ServedModel") -> int:
        """``<arch>.context_length`` in its GGUF's header; 0 with no local file to read."""
        header = self._header(model)
        return header.context_length() if header is not None else 0

    def kv_cache_mib(self, model: "ServedModel") -> Optional[int]:
        """Its KV cache for ``-c`` over its slots, from its GGUF's header (``kv_cache``); None
        with no local file, or a header lacking the attention shape."""
        header = self._header(model)
        layout = KvCacheLayout.from_header(header) if header is not None else None
        if layout is None:
            return None
        options = self.check_options(model)
        args = (*model.server_args, *options.extra_args)
        total = layout.bytes_for(model.ctx_size or options.ctx_size, self._parallel(model, args),
                                 unified=self._unified(args),
                                 cache_type=model.kv_cache_type or "f16")
        return math.ceil(total / _MIB)

    def _header(self, model: "ServedModel") -> Optional[GgufHeader]:
        options = self.check_options(model)
        if options.hf_repo or not options.model:
            return None
        try:
            return GgufHeader.read(Path(options.model))
        except (OSError, GgufError):
            return None

    @staticmethod
    def _unified(args: tuple[str, ...]) -> bool:
        return "-kvu" in args or "--kv-unified" in args

    @staticmethod
    def _parallel(model: "ServedModel", args: tuple[str, ...]) -> int:
        """Its slots: its own ``parallel``, else an ``-np`` among its arguments, else one.
        Only the spaced form is read: llama-server refuses ``--parallel=N`` as an unknown
        argument, so a model given one never starts."""
        if model.parallel:
            return model.parallel
        for flag in ("-np", "--parallel"):
            if flag in args:
                try:
                    return max(1, int(args[args.index(flag) + 1]))
                except (IndexError, ValueError):
                    return 1
        return 1

    def adapt_error(self, status: int, body: bytes) -> bytes:
        return ContextOverflow.adapt(status, body)

    def catalog_options(self, variant, mode, weights_dir) -> dict:
        """Its GGUF, unless ``llama-server`` fetches it itself (``hf_repo``); in GPU mode, every
        layer on the GPU."""
        options = {"gpu_layers": ALL_LAYERS} if mode is Mode.GPU else {}
        if variant.assets and "hf_repo" not in variant.options:
            asset = variant.assets[0]
            options["model"] = str(weights_dir / (asset.path or asset.name))
        return options
