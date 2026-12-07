"""``ServedModel``: one model this gateway serves, as the catalog and the serving layer see it.

0.5's hand-config ``[[models]]`` is still read as :class:`~omnia_infer.core.home.hand_models.
ModelSpec` (``model.py``, kept for the transition and for hand configs, §2.9). A managed home's
choice (prepared + selected, from the catalog) is turned into a ``ServedModel`` by
``services/inference/model_resolver.py``; this class carries no engine name (D6) — which engine
runs it is :class:`~omnia_infer.catalog.offer.backend_resolver.BackendResolver`'s decision, made
once at selection time.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping


@dataclasses.dataclass(frozen=True)
class ServedModel:
    #: What clients send as ``model``.
    id: str
    #: ``text`` | ``stt`` | ``tts`` | ``embeddings`` | ``image``.
    kind: str
    #: ``cpu`` | ``gpu``.
    mode: str
    #: Device memory it needs in this mode (0 on the CPU): from the resolved variant's ``fit``.
    required_mib: int = 0
    #: A text model's context size (llama.cpp's ``-c``); 0 for a kind that has none.
    ctx_size: int = 0
    #: Extra server arguments the resolved variant always runs with.
    server_args: tuple[str, ...] = ()
    #: ``[models.options]``-shaped overrides, read by the resolved engine's own ``Options``.
    options: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    #: How many replicas may run at once (``[[models]] replicas``; 1 keeps 0.5's behaviour).
    replicas: int = 1
