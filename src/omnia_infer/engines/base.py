"""What an engine is: one way of running models of one kind — the domain, never a running process.

    Batching          how one replica serves requests at once: ``none``, fixed ``slots``, or
                      ``continuous`` batching (§6.5)
    Engine            the ABC: ``builds`` per platform and mode, ``launch()``, ``support()``,
                      ``batching`` and ``sequence_limit()``, ``gauges`` (where one replica
                      publishes its load, §6.5)
    EngineSupport     per mode: supported | viable | reason_code | backend
    ENGINES, register_engine
                      name -> Engine subclass, one registry for every kind
    TextEngine, SpeechToTextEngine, TextToSpeechEngine, EmbeddingEngine, ImageEngine,
    OcrEngine, VoiceActivityEngine
                      the kind bases, each with its own paths

Stateless: the thing that actually runs is the serving layer's ``Worker``, constructed from what
:meth:`Engine.launch` returns. That keeps the engines free of any dependency on serving (§3.2): an
``Engine`` only ever describes what to run, on what this machine allows, never how a child
process is supervised.

Add an engine: subclass the kind base, declare ``Options`` and ``builds``, implement
:meth:`Engine.launch`, decorate with ``@register_engine("name")``, in ``engine.py`` of a folder
``engines/<kind>/<name>/`` (``registry.py`` finds it there); plus its locks beside it, and catalog
entries. No switch statement anywhere knows engine names (§2.3).
"""

from __future__ import annotations

import abc
import dataclasses
import enum
import math
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Optional, TypeVar

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.core.contracts.agent.gauges import EngineGauges
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.registry import Registry
from omnia_infer.engines.option_reader import EngineOptions, NoOptions
from omnia_infer.engines.requirements import InstallPlan

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.core.contracts.agent.launch import EngineEnv, ServedModel, WorkerLaunch
    from omnia_infer.core.devices import Device
    from omnia_infer.core.devices.machine import Environment
    from omnia_infer.core.home.tables import ContextSettings
    from omnia_infer.engines.platform_build import PlatformBuild


@dataclasses.dataclass(frozen=True)
class EngineSupport:
    #: A build exists for this platform/mode, and its ``needs`` are satisfied (or waived).
    supported: bool
    #: False: supported, but not worth offering (too slow, §2.4's ``viable=False``).
    viable: bool = True
    #: A short, stable code ("no_build", "glibc_too_old", "cuda_driver_too_old", "not_viable");
    #: "" when supported and viable.
    reason_code: str = ""
    #: The learner-facing sentence for ``reason_code``; "" when supported and viable.
    reason: str = ""
    #: Which build's backend serves it, when supported; "" for ``no_build``. Diagnostics only
    #: (D6): never shown to the learner.
    backend: str = ""


class Batching(str, enum.Enum):
    """How one replica of an engine serves requests at once (§6.5, D5)."""

    #: One request at a time.
    NONE = "none"
    #: A fixed number of slots, one request to a slot (llama.cpp's ``-np``).
    SLOTS = "slots"
    #: Continuous batching up to a sequence limit (vLLM's ``--max-num-seqs``).
    CONTINUOUS = "continuous"


class Engine(abc.ABC):
    """One way of running models of one kind."""

    #: The registry name (``@register_engine`` sets it); persisted in ``installed.json``.
    name: ClassVar[str] = ""
    kind: ClassVar[Kind]
    #: Diagnostics-only label ("faster-whisper"); never shown to the learner (D6).
    label: ClassVar[str] = ""
    Options: ClassVar[type] = NoOptions
    #: How one replica serves requests at once (§6.5): none, fixed slots, or continuous batching.
    batching: ClassVar[Batching] = Batching.NONE
    #: Where one replica publishes its load (§6.5); the agent scrapes it (D12). None by default.
    gauges: ClassVar[EngineGauges] = EngineGauges()
    #: Per platform and mode: data, never an ``if os ==`` (§2.4).
    builds: ClassVar[tuple["PlatformBuild", ...]] = ()

    def support(self, mode: Mode, env: "Environment") -> EngineSupport:
        """Generic, from :attr:`builds`: the first build matching ``(mode, env.platform)``."""
        build = self._build_for(mode, env)
        if build is None:
            return EngineSupport(supported=False, viable=False, reason_code="no_build",
                                 reason=f"no build of this for {env.platform.os}/"
                                        f"{env.platform.arch}/{env.platform.accelerator}")
        shortfall = build.shortfall(env)
        if shortfall:
            return EngineSupport(supported=False, viable=False, reason_code="unsupported_host",
                                 reason=shortfall, backend=self.name)
        return EngineSupport(supported=True, viable=build.viable,
                             reason_code="" if build.viable else "not_viable",
                             reason="" if build.viable else "too slow here", backend=self.name)

    def requirements(self, mode: Mode, env: "Environment") -> InstallPlan:
        """The matching build's install plan; empty when there is none for ``(mode, env)``."""
        build = self._build_for(mode, env)
        return build.plan(env) if build is not None else InstallPlan()

    def _build_for(self, mode: Mode, env: "Environment"):
        return next((b for b in self.builds if b.matches(mode, env.platform)), None)

    @abc.abstractmethod
    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
              port: int) -> "WorkerLaunch":
        """The argv/env that serves ``model`` on ``device``, inside the engine's own ``env``,
        listening on the loopback ``port`` the caller already picked for this replica."""

    def sequence_limit(self, model: "ServedModel") -> int:
        """Requests one replica of ``model`` takes at once, which the gateway admits: 1 for an
        engine that does not batch; else ``max(1, model.parallel)``."""
        if self.batching is Batching.NONE:
            return 1
        return max(1, model.parallel)

    def device_need(self, model: "ServedModel", mode: Mode) -> int:
        """Device memory ``model`` takes in ``mode``: what it declares, unless this engine
        computes on the CPU in that mode (then 0: the device only holds its place)."""
        return model.required_mib if self.computes_on_gpu_in(mode) else 0

    def computes_on_gpu_in(self, mode: Mode) -> bool:
        """Whether a model in ``mode`` computes on a GPU with this engine; False for an engine
        that has no GPU build at all (faster-whisper's GPU mode is the exception elsewhere)."""
        return mode == Mode.GPU

    def can_offload(self, model: "ServedModel") -> bool:
        """Whether part of ``model``'s weights may stay in system RAM, so it runs on a GPU a
        little too small for all of them (placement's bounded offload). False unless an engine
        says how (:meth:`offloaded`)."""
        return False

    def offloaded(self, model: "ServedModel", share: float) -> "ServedModel":
        """``model`` with ``share`` (0..1) of its weights kept in system RAM: its options say so,
        and its ``required_mib`` is what stays on the GPU. Only asked where
        :meth:`can_offload` said yes."""
        raise NotImplementedError(f"{self.name} cannot keep weights in system RAM")

    @staticmethod
    def _with_offload(model: "ServedModel", share: float, **options: Any) -> "ServedModel":
        """``model``, ``options`` laid over its own, needing ``share`` less of its device."""
        return dataclasses.replace(model, options={**model.options, **options},
                                   required_mib=math.ceil(model.required_mib * (1.0 - share)))

    def context_tokens(self, model: "ServedModel") -> int:
        """The tokens one request to ``model`` may hold, prompt and output together, as this
        engine serves it; 0 for an engine with no such window, or one that does not say."""
        return 0

    def unused_context(self, settings: "ContextSettings") -> tuple[str, ...]:
        """The keys ``settings`` names that this engine does not use (each meant for another
        engine): :meth:`with_context` ignores them, and the gateway warns once at start. Every
        key it names unless an engine says otherwise."""
        return settings.named()

    def with_context(self, model: "ServedModel", settings: "ContextSettings",
                     trained: int = 0) -> "ServedModel":
        """``model`` with an operator's context ``settings`` laid over the catalog's, checked;
        a key this engine does not use (:meth:`unused_context`) is ignored. ``trained`` is the
        context the catalog records the model was trained on, for weights that do not say so
        themselves; 0 when it records none.

        Raises:
            ConfigError: a setting this engine uses but cannot run; or one request would get no
                token, or more than the model was trained on.
        """
        settings = settings.without(self.unused_context(settings))
        if not settings:
            return model
        configured = self._apply_context(model, settings)
        window = self.context_tokens(configured)
        said = f'[context."{model.id}"] (ctx_size also from OMNIA_INFER_CTX_SIZE)'
        if window < 1:
            raise ConfigError(f"{said}: ctx_size {configured.ctx_size} over "
                              f"{configured.parallel} parallel slots leaves no room for a request")
        limit = self.trained_context(configured) or trained
        if limit and window > limit:
            raise ConfigError(f"{said}: one request to {model.id!r} would hold {window} tokens, "
                              f"beyond the {limit} it was trained on; lower ctx_size, or raise "
                              "parallel")
        return configured

    def _apply_context(self, model: "ServedModel", settings: "ContextSettings") -> "ServedModel":
        """``settings`` (only keys this engine uses) laid over ``model``, or ``ConfigError`` for
        one it cannot run."""
        return self._laid_over(model, settings)

    @staticmethod
    def _laid_over(model: "ServedModel", settings: "ContextSettings") -> "ServedModel":
        """``model`` with each setting ``settings`` names in place of its own."""
        return dataclasses.replace(model, ctx_size=settings.ctx_size or model.ctx_size,
                                   parallel=settings.parallel or model.parallel,
                                   kv_cache_type=settings.kv_cache_type or model.kv_cache_type)

    def trained_context(self, model: "ServedModel") -> int:
        """The context ``model``'s own weights say it was trained on; 0 where they do not."""
        return 0

    def kv_cache_mib(self, model: "ServedModel") -> Optional[int]:
        """What ``model``'s KV cache takes for its window, as this engine serves it; None where
        the engine cannot tell (placement then keeps the catalog's figure)."""
        return None

    def fitted(self, model: "ServedModel", budget_mib: int) -> "ServedModel":
        """``model`` as it fits in ``budget_mib`` of the machine's memory: unchanged unless an
        engine can serve a shorter window instead of failing to start (vllm-metal)."""
        return model

    def adapt_error(self, status: int, body: bytes) -> bytes:
        """A reply's body as the client is to see it; unchanged unless an engine words its own
        errors oddly (llama.cpp's context-overflow message, ``text.llamacpp.ContextOverflow``)."""
        return body

    def weights_options(self, weights_dir: "Path", variant: Any) -> dict[str, Any]:
        """The ``[models.options]`` this engine needs to find its weights at ``weights_dir``
        (``FetchWeightsStep`` wrote there, or it is to be found there once an operator's own
        download lands) — empty for an engine whose ``Options`` names nothing of the sort (it
        resolves its own weights path some other way, e.g. from ``EngineEnv.model_cache``
        inside :meth:`launch` itself). Never overrides an option ``variant.options`` already
        fixed (the catalog's own, e.g. a real HF repo id).

        ``variant`` is read structurally (``.assets``), never imported by type: a catalog
        ``ModelVariant`` is the only caller today, but ``engines`` stays free of any
        dependency on ``catalog`` either way (§3.2, same reason ``launch()`` takes a plain
        ``ServedModel`` instead)."""
        return {}

    def check_options(self, model: "ServedModel") -> Any:
        """``model``'s options as this engine's ``Options``, or ``ConfigError`` naming the
        mistake."""
        return EngineOptions(self.Options).read(model, f"model {model.id!r} ({self.name})")


T = TypeVar("T", bound=type)

#: One registry for every kind of engine — text, stt, tts, embeddings, image, ocr, vad alike.
ENGINES: Registry = Registry("engine")


def register_engine(name: str) -> Callable[[T], T]:
    return ENGINES.register(name)


class TextEngine(Engine):
    kind: ClassVar[Kind] = Kind.TEXT
    chat_path: ClassVar[str] = "/v1/chat/completions"
    completions_path: ClassVar[str] = "/v1/completions"
    #: Whether it can publish its prefix cache's KV events (§6.5's ``kv_events`` capability,
    #: D25): its ``kv_events`` option then turns them on, with its launch's ``kv_events``.
    publishes_kv_events: ClassVar[bool] = False


class SpeechToTextEngine(Engine):
    kind: ClassVar[Kind] = Kind.STT
    transcription_path: ClassVar[str] = "/v1/audio/transcriptions"
    word_timestamps: ClassVar[bool] = True

    def _worker_argv(self, model: "ServedModel", env: "EngineEnv", port: int,
                     model_dir: "Path", *extra: str) -> tuple[str, ...]:
        """The speech worker's command line for ``model``: the recogniser this engine names,
        the weights' folder, the model's id, the loopback port, the live transcription's
        decoder (``OMNIA_INFER_STT_STREAMING``, 1.5), the model's ``additional_config`` (JSON,
        only when it has one) and then ``extra``, this engine's own flags (D45: one template,
        each engine adds only what is its own)."""
        import json

        from omnia_infer import envs

        name = getattr(type(self), "registry_name", self.name)
        argv = (str(env.python), "-m", "omnia_infer.engines.stt.worker", "--engine", name,
                "--model-dir", str(model_dir), "--model-id", model.id,
                "--host", "127.0.0.1", "--port", str(port),
                "--streaming", envs.OMNIA_INFER_STT_STREAMING)
        if model.additional_config:
            argv += ("--additional-config",
                     json.dumps(model.additional_config, sort_keys=True, separators=(",", ":")))
        return argv + tuple(extra)

    @staticmethod
    def _language_flag(language: str) -> tuple[str, ...]:
        """``--language <code>`` when a model's options force one (an English-only model whose
        id has no ``.en``); nothing otherwise."""
        return ("--language", language) if language else ()

    @staticmethod
    def _folder_options(weights_dir: "Path", variant: Any) -> dict[str, Any]:
        """``{"model": "<id>/<folder>"}``: the folder inside the model's own where the variant's
        files go (its ``[[weights]]`` row's ``folder``, read from its first asset), so two
        variants' files never meet; the model's folder itself when they have none."""
        from pathlib import PurePosixPath

        assets = getattr(variant, "assets", ())
        if not assets:
            return {"model": weights_dir.name}
        folder = PurePosixPath(assets[0].path).parent
        return {"model": f"{weights_dir.name}/{folder}" if str(folder) != "." else
                weights_dir.name}

    @staticmethod
    def model_dir(model: str, env: "EngineEnv") -> "Path":
        """``model`` if absolute, else ``env.model_cache / "stt" / model``: the kind-named
        folder every engine's cache sits under, where ``HomeLayout.model_dir("stt", id)``
        fetches into."""
        from pathlib import Path

        given = Path(model).expanduser()
        return given if given.is_absolute() else env.model_cache / "stt" / given


class TextToSpeechEngine(Engine):
    kind: ClassVar[Kind] = Kind.TTS
    speech_path: ClassVar[str] = "/v1/audio/speech"
    formats: ClassVar[tuple[str, ...]] = ("mp3", "wav")

    def voices(self, spec: Any) -> list:
        """Every voice this model's catalog entry declares; an engine that narrows it (a
        single-speaker Piper voice already is one) overrides this."""
        return list(getattr(spec, "voices", ()))


class EmbeddingEngine(Engine):
    kind: ClassVar[Kind] = Kind.EMBEDDINGS
    embeddings_path: ClassVar[str] = "/v1/embeddings"

    def dimensions(self, spec: Any) -> int:
        return int(getattr(spec, "dimensions", 384))


class ImageEngine(Engine):
    kind: ClassVar[Kind] = Kind.IMAGE
    generations_path: ClassVar[str] = "/v1/images/generations"


class OcrEngine(Engine):
    """Text read off a page image, with its layout (1.6, D51)."""

    kind: ClassVar[Kind] = Kind.OCR
    ocr_path: ClassVar[str] = "/v1/ocr"


class VoiceActivityEngine(Engine):
    """Where a live recording is speech (1.7, D52)."""

    kind: ClassVar[Kind] = Kind.VAD
    activity_path: ClassVar[str] = "/v1/audio/activity"
