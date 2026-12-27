"""``SpeechToTextEngine``: what every engine of this kind offers the gateway. Speech in, text
out."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from omnia_infer.client.schemas.values import Kind
from omnia_infer.engines.base import Engine

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel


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
