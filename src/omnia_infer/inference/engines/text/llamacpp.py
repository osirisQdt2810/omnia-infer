"""llama.cpp's ``llama-server``: GGUF models, portable across every platform and mode.

    LlamaCppEngine   the engine, ``"llamacpp"``
    ContextOverflow  its context-overflow 400, said plainly

Pinned builds and the shared CUDA runtime (§2.4 "Download economy"), moved byte for byte from
0.5's ``managed/pins/builds.py`` (release ``b12977``) and ``managed/pins/gpu_libs.py``.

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
from omnia_infer.core.errors import ConfigError
from omnia_infer.devices.machine import GlibcAtLeast, PlatformPattern
from omnia_infer.inference.engines.base import Batching, TextEngine, register_engine
from omnia_infer.inference.engines.gauges import EngineGauges
from omnia_infer.inference.engines.launch import WorkerLaunch
from omnia_infer.inference.engines.platform_build import PlatformBuild
from omnia_infer.inference.engines.requirements import (
    BinaryRequirement,
    GpuLibsRequirement,
    InstallPlan,
)
from omnia_infer.inference.engines.text.gguf_header import GgufError, GgufHeader
from omnia_infer.inference.engines.text.kv_cache import KvCacheLayout

if TYPE_CHECKING:
    from omnia_infer.core.home.tables import ContextSettings
    from omnia_infer.devices import Device
    from omnia_infer.devices.machine import Environment
    from omnia_infer.inference.engines.launch import EngineEnv, ServedModel

_RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b12977"
#: Where each archive keeps ``llama-server``: the macOS and Linux tarballs under a release
#: folder, the Windows zips at their root, beside the DLLs it loads.
_IN_FOLDER = "llama-b12977/llama-server"
_AT_ROOT_EXE = "llama-server.exe"
_MIB = 1024 * 1024

# cuBLAS 12.8 (CTranslate2 and llama.cpp both load it; shared, §2.4).
_CUBLAS = {
    ("linux", "x86_64"): GpuLibsRequirement(
        "12.8",
        "https://files.pythonhosted.org/packages/dc/61/e24b560ab2e2eaeb3c839129175fb330dfcfc29e"
        "5203196e5541a4c44682/nvidia_cublas_cu12-12.8.4.1-py3-none-manylinux_2_27_x86_64.whl",
        "8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142", 594346921),
    ("windows", "x86_64"): GpuLibsRequirement(
        "12.8",
        "https://files.pythonhosted.org/packages/70/61/7d7b3c70186fb651d0fbd35b01dbfc8e755f69fd5"
        "8f817f3d0f642df20c3/nvidia_cublas_cu12-12.8.4.1-py3-none-win_amd64.whl",
        "47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af", 567544208),
}


def _binary(name: str, archive_bytes: int, sha256: str, binary_path: str) -> BinaryRequirement:
    return BinaryRequirement(f"{_RELEASE}/{name}", sha256, archive_bytes, binary_path)


_MAC_ARM_CPU = _binary("llama-b12977-bin-macos-arm64.tar.gz", 17066377,
                      "3eca6041c3a4e1a42c56136c34b88c55f5dc52028b8947f3e688548de1d7b1c9",
                      _IN_FOLDER)
_WIN_CPU = _binary("llama-b12977-bin-win-cpu-x64.zip", 25598865,
                   "1c61e1b217253870cd32b1f8b066c8d9873776b30a3f26720f33468361dd78f8",
                   _AT_ROOT_EXE)
_LINUX_CPU = _binary("llama-b12977-bin-ubuntu-x64.tar.gz", 23770604,
                     "59087e9af2e630a53bc41949c297b69a34d8c2b5aa6b60e1aa1fe11804d0a76b",
                     _IN_FOLDER)
_WIN_VULKAN = _binary("llama-b12977-bin-win-vulkan-x64.zip", 38599391,
                      "7eb25d19b6279242eadcd6bca45a1ffb2660b7de7fe074014ae6e2dc739c511f",
                      _AT_ROOT_EXE)
_LINUX_VULKAN = _binary("llama-b12977-bin-ubuntu-vulkan-x64.tar.gz", 36505403,
                        "0c594d3959fc30b3bec61f7a6a488552bc78d97f3793ebd9e96400a4c168381a",
                        _IN_FOLDER)
_WIN_CUDA = _binary("llama-b12977-bin-win-cuda-12.4-x64.zip", 375547503,
                    "0a95aeee1a1289fb88b982f40885d9a404a5d924d127c8f8b75e6242a24a9591",
                    _AT_ROOT_EXE)
_LINUX_CUDA = _binary("llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz", 229754183,
                      "894a5a682bf6dd95782b2f3225da8eb042ec99dc1d934b0d6d8ac1088a2b9ef9",
                      _IN_FOLDER)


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
    #: An operator's own ``llama-server``, in place of the engine env's; "" for the env's own.
    binary: str = ""
    ctx_size: int = 4096
    #: Layers offloaded to the GPU (0 on CPU; a large number offloads everything).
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
        binary = options.binary or self._managed_binary(env)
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
    def _managed_binary(env: "EngineEnv") -> str:
        """The ``llama-server`` this engine's install unpacked into ``env``.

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

    def _apply_context(self, model: "ServedModel", settings: "ContextSettings") -> "ServedModel":
        return self._laid_over(model, settings)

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

    def weights_options(self, weights_dir, variant) -> dict:
        if not variant.assets:
            return {}
        asset = variant.assets[0]
        return {"model": str(weights_dir / (asset.path or asset.name))}
