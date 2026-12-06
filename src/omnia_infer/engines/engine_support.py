"""``EngineSupport``: whether one engine can serve one mode on this machine, and why not.

``supported``/``viable`` are independent (§2.4): a build with ``viable=False`` (kokoro on an
Apple GPU, measured slower than the CPU) is still ``supported`` — it would run — but is not
worth recommending. ``catalog.offer.availability.AvailabilityResolver`` is what turns these two
flags into ``no_build`` / ``blocked`` / ``available`` for the API and the UI.
"""

from __future__ import annotations

import dataclasses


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
