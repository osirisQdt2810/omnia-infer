"""The KV block keys, the prefix index and an agent's engine-hash map behind one contract (D25,
D43), in omnia-infer's own Python or in the ``omnia-infer-kv`` Rust wheel.

    contract.py  KvKeys (the ABC), KvIndexCore, EngineKeyerCore: what every implementation does
    chain.py     KeyChain: the kv.v1 chained keys in Python; PackedKeys: keys keeping their bytes
    index.py     PythonIndex, ReplicaBlocks: a pool's runs and what each holds, in Python
    keyer.py     PythonEngineKeyer: one run's engine hashes -> keys, in Python
    pure.py      PythonKvKeys: the three above, the oracle and the fallback
    rust.py      RustKvKeys, RustEngineKeyer: the wheel's
    selector.py  KvKeysSelector: which one runs (OMNIA_INFER_KV_KEYS=auto|python|rust)

Callers depend on ``KvKeys`` only, through ``KvKeysSelector.selected()``.
"""

from omnia_infer.core.kv_keys.chain import KeyChain, PackedKeys
from omnia_infer.core.kv_keys.contract import EngineKeyerCore, KvIndexCore, KvKeys
from omnia_infer.core.kv_keys.index import PythonIndex, ReplicaBlocks, unpacked
from omnia_infer.core.kv_keys.keyer import PythonEngineKeyer
from omnia_infer.core.kv_keys.pure import PythonKvKeys
from omnia_infer.core.kv_keys.rust import RustEngineKeyer, RustKvKeys
from omnia_infer.core.kv_keys.selector import KvKeysSelector

__all__ = ["EngineKeyerCore", "KeyChain", "KvIndexCore", "KvKeys", "KvKeysSelector",
           "PackedKeys", "PythonEngineKeyer", "PythonIndex", "PythonKvKeys", "ReplicaBlocks",
           "RustEngineKeyer", "RustKvKeys", "unpacked"]
