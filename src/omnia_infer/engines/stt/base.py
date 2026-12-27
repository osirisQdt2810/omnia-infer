"""``SpeechToTextEngine``: what every engine of this kind offers the gateway. Speech in, text
out."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

from omnia_infer import envs
from omnia_infer.client.schemas.values import Kind
from omnia_infer.engines.base import WorkerEngine


class SpeechToTextEngine(WorkerEngine):
    """Each has the options ``model`` (where its weights are) and ``language`` (the one a model
    speaks, where it speaks one)."""

    kind: ClassVar[Kind] = Kind.STT

    def weights_dir(self, model, env) -> Path:
        """The option ``model``: a folder under ``<models>/stt``, or an absolute path."""
        given = Path(self.check_options(model).model).expanduser()
        return given if given.is_absolute() else env.model_cache / self.kind.value / given

    def catalog_options(self, variant, mode, weights_dir) -> dict[str, Any]:
        """``{"model": "<id>/<folder>"}``, as a person would write it."""
        folder = self.variant_folder(variant, weights_dir)
        return {"model": folder.relative_to(weights_dir.parent).as_posix()}

    def worker_settings(self, model, device) -> dict[str, Any]:
        """The live decoder this server asks for (``OMNIA_INFER_STT_STREAMING``, 1.5), and what the
        catalog says of the model to this engine: its table ``stt.<engine>`` in the variant's
        ``additional_config`` (D45)."""
        return {**super().worker_settings(model, device),
                "streaming": envs.OMNIA_INFER_STT_STREAMING,
                **model.additional_config.get(f"{self.kind.value}.{self.registry_name}", {})}
