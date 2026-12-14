"""The name the model is asked for by: the gateway sends each request with ``model`` set to the
catalog id (vLLM's ``--served-model-name`` answers to it), while ``mlx_lm.server`` loads
whatever a request names, a Hugging Face repo id included, and maps only its own ``--model``
value (as ``default_model``) to the model it started with. This patch maps one more name there.

    ServedName  ``apply(name)`` -> whether it patched
"""

from __future__ import annotations

import functools
import logging
from typing import Any

_LOG = logging.getLogger("omnia_ext_mlx")


class ServedName:
    #: What ``ModelProvider.load`` maps the ``--model`` value to.
    DEFAULT: str = "default_model"

    def apply(self, name: str) -> bool:
        """Make requests for ``name`` load the server's own ``--model``; False (logged) when
        this mlx-lm has no ``ModelProvider.load`` to wrap."""
        import mlx_lm.server

        provider = getattr(mlx_lm.server, "ModelProvider", None)
        load = getattr(provider, "load", None)
        if not name or load is None:
            _LOG.warning("mlx-lm has no ModelProvider.load: requests must name the model's "
                         "path, not %r", name)
            return False

        @functools.wraps(load)
        def loaded(self: Any, model_path: str, *args: Any, **kwargs: Any) -> Any:
            return load(self, ServedName.DEFAULT if model_path == name else model_path, *args,
                        **kwargs)

        provider.load = loaded
        return True
