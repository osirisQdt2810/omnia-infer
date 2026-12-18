"""The KV block keys, the prefix index and an agent's engine-hash map behind one contract (D25,
D43), in omnia-infer's own Python or in the ``omnia-infer-kv`` Rust wheel.

    contract.py  KvKeys (the ABC), KvIndexCore, EngineKeyerCore: what every implementation does
    chain.py     KeyChain: the kv.v1 chained keys in Python; PackedKeys: keys keeping their bytes
                 (shared by both implementations)
    selector.py  KvKeysSelector: which one runs (OMNIA_INFER_KV_KEYS=auto|python|rust)
    pure/        PythonKvKeys, PythonIndex, ReplicaBlocks, PythonEngineKeyer: the keys, index and
                 keyer in Python, the oracle and the fallback
    rust/        RustKvKeys, RustEngineKeyer: the wheel's

Callers depend on ``KvKeys`` only, through ``KvKeysSelector.selected()``.
"""

from omnia_infer.core.kv_keys.chain import KeyChain, PackedKeys
from omnia_infer.core.kv_keys.contract import EngineKeyerCore, KvIndexCore, KvKeys
from omnia_infer.core.kv_keys.pure import (
    PythonEngineKeyer,
    PythonIndex,
    PythonKvKeys,
    ReplicaBlocks,
    unpacked,
)
from omnia_infer.core.kv_keys.rust import RustEngineKeyer, RustKvKeys
from omnia_infer.core.kv_keys.selector import KvKeysSelector

__all__ = ["EngineKeyerCore", "KeyChain", "KvIndexCore", "KvKeys", "KvKeysSelector",
           "PackedKeys", "PythonEngineKeyer", "PythonIndex", "PythonKvKeys", "ReplicaBlocks",
           "RustEngineKeyer", "RustKvKeys", "unpacked"]
