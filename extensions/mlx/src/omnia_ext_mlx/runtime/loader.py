"""The one patch the mlx extension applies at load (§6.12's second extension point): mlx-lm's
model loader is wrapped so each model it loads is handed to an optimisation's swap.
Version-guarded: on an mlx-lm the extension was not tested with, nothing is patched and the
model serves stock.

    LoadPatch  ``apply()`` -> whether it patched
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Callable, Optional

from omnia_ext_mlx.patch.guard import VersionGuard

_LOG = logging.getLogger("omnia_ext_mlx")


class LoadPatch:
    def __init__(self, swap: Callable[[Any], int], *, name: str = "",
                 guard: Optional[VersionGuard] = None) -> None:
        self._swap = swap
        self._name = name
        self._guard = guard or VersionGuard("mlx-lm")

    def apply(self) -> bool:
        """Wrap mlx-lm's loader; False (logged) on an untested mlx-lm, so the model serves
        stock."""
        version = self._guard.installed()
        if not self._guard.allows(version):
            _LOG.warning("mlx-lm %s is not a version the extension was tested with (%s): "
                         "serving stock", version or "(none)",
                         ", ".join(sorted(self._guard.tested)))
            return False
        import mlx_lm.server
        import mlx_lm.utils

        wrapped = self._wrapped(mlx_lm.utils.load)
        mlx_lm.utils.load = wrapped
        mlx_lm.server.load = wrapped
        _LOG.info("mlx-lm %s: the loader applies %s", version, self._name or "a swap")
        return True

    def _wrapped(self, load: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(load)
        def loaded(*args: Any, **kwargs: Any) -> Any:
            result = load(*args, **kwargs)
            model = result[0] if isinstance(result, tuple) else result
            _LOG.info("%s swapped %d layer(s)", self._name or "the swap", self._swap(model))
            return result

        return loaded
