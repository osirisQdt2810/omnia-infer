"""omnia-infer's KV block keys and prefix index in Rust (D43): ``keys_of``, ``packed_of`` and
``seed`` (the ``kv.v1`` chained keys), ``KvIndex`` (what each replica run holds) and
``EngineKeyer`` (an agent's engine hash -> key map). omnia-infer reaches it only through
``omnia_infer.core.native``; its pure-Python twin is the oracle."""

from omnia_infer_kv._native import MAX_BLOCKS, EngineKeyer, KvIndex, keys_of, packed_of, seed

__version__ = "0.1.0"
__all__ = ["MAX_BLOCKS", "EngineKeyer", "KvIndex", "__version__", "keys_of", "packed_of", "seed"]
