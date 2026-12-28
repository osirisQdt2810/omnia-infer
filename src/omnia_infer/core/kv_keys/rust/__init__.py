"""The KV keys of the ``omnia-infer-kv`` wheel (``native/rust/kv-keys``, D43).

    keys.py  Calls the compiled Rust package.
"""

from omnia_infer.core.kv_keys.rust.keys import RustEngineKeyer, RustKvKeys

__all__ = ["RustEngineKeyer", "RustKvKeys"]
