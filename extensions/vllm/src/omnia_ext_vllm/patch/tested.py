"""Generated from ``deploy/deps/manifest.toml`` by ``omnia-infer deps generate``: do not edit
(D39). What ``omnia-ext-vllm`` is tested with, from its ``[[wheel]]`` row's
``tested_with`` (each pinned by the locks of the engines it is installed into): its version
guard serves stock on anything else.

    TESTED_WITH   package -> the versions tested
"""

from __future__ import annotations

TESTED_WITH: dict[str, frozenset[str]] = {
    "vllm": frozenset({"0.16.0"}),
}
