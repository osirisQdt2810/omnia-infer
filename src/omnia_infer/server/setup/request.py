"""A ``PUT /setup`` body, read against what the home serves now.

Two forms, which may be mixed:

- 0.5's, each model with its own mode: ``{"text": {"model": id, "mode": "gpu"}, "stt":
  [{"model": id, "mode": "cpu"}]}``.
- 0.4's, one mode for every model: ``{"mode": "gpu", "text": id, "stt": [id, ...]}``. ``mode``
  moves every model kept to it, and every model named by id alone runs in it.

A key left out keeps the current choice; ``""``, ``null`` or ``[]`` clears it. ``image`` is
accepted only to clear: a managed home has no image engine.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Union

from omnia_infer.config import MODES, ModelChoice
from omnia_infer.managed import Selection
from omnia_infer.server.setup.errors import SetupRefused

#: The keys a body may hold.
_KEYS = frozenset({"mode", "text", "stt", "image", "load"})
#: One model as a body names it: an id alone, or with its mode.
Entry = Union[str, ModelChoice]
_SHAPE = ('the body must be {"text"?: {"model": "<id>", "mode": "cpu"|"gpu"}|"<id>"|"", '
          '"stt"?: [{"model": "<id>", "mode": "cpu"|"gpu"}|"<id>", ...], "mode"?: "cpu"|"gpu", '
          '"load"?: true}')


@dataclasses.dataclass(frozen=True)
class SetupRequest:
    """What a client asked for: the selection to serve, and whether to start it at once."""

    selection: Selection
    load: bool = True

    @classmethod
    def parse(cls, body: Any, current: Selection) -> SetupRequest:
        """``body``, applied to ``current`` (see the module docstring).

        Raises:
            SetupRefused: ``bad_request``, naming what the body must be; ``unavailable`` for an
                image model.
        """
        if not isinstance(body, dict) or set(body) - _KEYS:
            raise SetupRefused("bad_request", _SHAPE)
        mode = body.get("mode")
        if mode is not None and mode not in MODES:
            raise SetupRefused("bad_request", f'"mode" must be one of {", ".join(MODES)}')
        load = body.get("load", True)
        if not isinstance(load, bool):
            raise SetupRefused("bad_request", '"load" must be true or false')
        if body.get("image") not in (None, "", {}):
            raise SetupRefused("unavailable", "this server has no image engine to set up: a "
                               "managed home serves text and speech models")
        text = cls._text(body["text"]) if "text" in body else None
        stt = [] if "stt" in body and body["stt"] is None else body.get("stt")
        if stt is not None:
            if not isinstance(stt, list):
                raise SetupRefused("bad_request", '"stt" must be a list of models')
            stt = [cls._entry(item, '"stt"') for item in stt]
        try:
            return cls(current.changed(mode=mode, text=text, stt=stt), load)
        except ValueError as exc:
            raise SetupRefused("bad_request", str(exc)) from None

    @classmethod
    def _text(cls, raw: Any) -> Entry:
        """``text``: ``""`` (or null) to clear it, else a model."""
        return "" if raw in (None, "") else cls._entry(raw, '"text"')

    @staticmethod
    def _entry(raw: Any, where: str) -> Entry:
        """One model: an id, or ``{"model": id, "mode"?: "cpu"|"gpu"}`` (without ``mode``, an
        id alone)."""
        if isinstance(raw, str) and raw:
            return raw
        if not isinstance(raw, dict) or "model" not in raw or set(raw) - {"model", "mode"}:
            raise SetupRefused("bad_request", f'{where}: each model must be "<id>" or '
                               '{"model": "<id>", "mode": "cpu"|"gpu"}')
        model, mode = raw["model"], raw.get("mode")
        if not isinstance(model, str) or not model:
            raise SetupRefused("bad_request", f'{where}: "model" must be a model id')
        if mode is None:
            return model
        if mode not in MODES:
            raise SetupRefused("bad_request", f'{where}: "mode" must be one of '
                               f'{", ".join(MODES)}, not {mode!r}')
        return ModelChoice(model, mode)
