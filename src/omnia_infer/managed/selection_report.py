"""What a server serves, as ``selection`` in ``/capabilities`` and in ``GET /setup``.

0.4's keys are kept for its clients: ``mode`` (one for the whole server), ``text`` (an id) and
``stt`` (ids). 0.5 adds each model with its own mode in ``choices``::

    "choices": {"text": {"model": "gemma-4-26b-a4b-it", "mode": "gpu", "runs_on": "gpu",
                         "viable": true},
                "stt": [{"model": "whisper-large-v3-turbo", "mode": "cpu", "runs_on": "cpu",
                         "viable": false}]},
    "on_gpu": ["gemma-4-26b-a4b-it"]

``runs_on`` is where the model computes: a speech model chosen in GPU mode runs on the CPU off
CUDA. ``viable`` is false for a model too slow to recommend where it runs (it runs all the same),
null for one that is not pinned. ``on_gpu`` lists the models that compute on a GPU: what
``POST /stop {"device": "gpu"}`` stops. A server whose models are set in a hand-written config
reports them the same way, each in the mode it runs in, its image model too.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from omnia_infer.config import AppConfig, ModelChoice
from omnia_infer.managed.pins import ModelCatalog


class SelectionReport:
    """Reports a served config's selection, its models' modes and where they run."""

    def __init__(self, catalog: Optional[ModelCatalog] = None) -> None:
        self.catalog = catalog or ModelCatalog()

    def report(self, config: Optional[AppConfig], current_mode: str,
               on_gpu: Optional[Mapping[str, bool]] = None) -> tuple[bool, dict[str, Any]]:
        """Whether the server is managed, and what it serves.

        Args:
            config: The config served (or the home's); None when there is none.
            current_mode: The mode of the server's devices: 0.4's ``mode`` when no model is
                chosen, or for a hand-written config.
            on_gpu: Whether each running model computes on a GPU, as the gateway placed it;
                a model not in it is judged from its config.
        """
        if config is None:
            return False, self._shape(current_mode, None, [], None)
        placed = dict(on_gpu or {})
        managed = config.managed
        if managed is not None:
            text = self._entry(config, placed, managed.text) if managed.text else None
            stt = [self._entry(config, placed, choice) for choice in managed.stt]
            return True, self._shape(managed.mode or current_mode, text, stt, None)
        entries = {kind: [self._entry(config, placed, ModelChoice(
            m.id, self.runs_on(config, placed, m.id, "cpu"))) for m in config.models_of(kind)]
            for kind in ("text", "stt", "image")}
        return False, self._shape(current_mode, (entries["text"] or [None])[0], entries["stt"],
                                  (entries["image"] or [None])[0])

    @staticmethod
    def runs_on(config: AppConfig, on_gpu: Mapping[str, bool], model_id: str, mode: str) -> str:
        """Where ``model_id`` computes, ``gpu`` or ``cpu``: as the gateway placed it
        (``on_gpu``), else by its config; ``mode`` when that does not say (a probe left to
        ``auto``, an engine not registered here)."""
        if model_id in on_gpu:
            return "gpu" if on_gpu[model_id] else "cpu"
        import omnia_infer.platforms  # noqa: F401 - registers the platform-only engines
        from omnia_infer.engines import ENGINES

        spec = next((m for m in config.models if m.id == model_id), None)
        probe = (spec.probe or config.devices.probe) if spec is not None else "auto"
        if spec is None or probe == "auto":
            return mode
        try:
            return "gpu" if ENGINES.get(spec.engine).computes_on_gpu(probe) else "cpu"
        except KeyError:
            return mode

    def _entry(self, config: AppConfig, on_gpu: Mapping[str, bool],
               choice: ModelChoice) -> dict[str, Any]:
        runs_on = self.runs_on(config, on_gpu, choice.model, choice.mode)
        try:
            viable: Optional[bool] = self.catalog.get(choice.model).needs(runs_on).viable
        except KeyError:  # a hand config's own model: not one of ours to judge
            viable = None
        return {**choice.to_dict(), "runs_on": runs_on, "viable": viable}

    @staticmethod
    def _shape(mode: str, text: Optional[dict], stt: list[dict],
               image: Optional[dict]) -> dict[str, Any]:
        choices: dict[str, Any] = {"text": text, "stt": stt}
        if image is not None:
            choices["image"] = image
        chosen = [entry for entry in (text, *stt, image) if entry is not None]
        return {"mode": mode, "text": text["model"] if text else "",
                "stt": [entry["model"] for entry in stt], "choices": choices,
                "on_gpu": [entry["model"] for entry in chosen if entry["runs_on"] == "gpu"]}
