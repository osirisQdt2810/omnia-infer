"""A ``PUT /setup`` body, read against what the home serves now."""

from __future__ import annotations

import dataclasses
from typing import Any

from omnia_infer.config import MODES, ManagedConfig
from omnia_infer.managed import Selection
from omnia_infer.server.setup.errors import SetupRefused

#: The keys a body may hold.
_KEYS = frozenset({"mode", "text", "stt", "load"})


@dataclasses.dataclass(frozen=True)
class SetupRequest:
    """What a client asked for: the selection to serve, and whether to start it at once."""

    selection: Selection
    load: bool = True

    @classmethod
    def parse(cls, body: Any, current: ManagedConfig) -> SetupRequest:
        """``body``, an omitted key keeping ``current``'s choice and ``""`` or ``[]`` clearing it.

        Raises:
            SetupRefused: ``bad_request``, naming what the body must be.
        """
        if not isinstance(body, dict) or set(body) - _KEYS:
            raise SetupRefused("bad_request", 'the body must be {"mode"?: "cpu"|"gpu", '
                               '"text"?: "<id>"|"", "stt"?: ["<id>", ...], "load"?: true}')
        mode = body.get("mode", current.mode)
        text = body.get("text", current.text)
        stt = body.get("stt", list(current.stt))
        load = body.get("load", True)
        if mode not in MODES:
            raise SetupRefused("bad_request", f'"mode" must be one of {", ".join(MODES)}')
        if not isinstance(text, str):
            raise SetupRefused("bad_request", '"text" must be a model id, or "" for none')
        if not isinstance(stt, list) or not all(isinstance(i, str) and i for i in stt):
            raise SetupRefused("bad_request", '"stt" must be a list of model ids')
        if not isinstance(load, bool):
            raise SetupRefused("bad_request", '"load" must be true or false')
        return cls(Selection(mode, text, tuple(dict.fromkeys(stt))), load)
