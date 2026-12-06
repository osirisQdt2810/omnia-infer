"""Who may call the gateway (moved from 0.5's ``server/access/``; ``AccessGuard``/
``ScopePolicy`` move to ``api/security/``, which is where a route lives, §2.2).

    token_store.py   TokenStore (unchanged: SHA-256 only, re-read on change)
    token_holder.py  TokenHolder(name, scopes) + Scope
    lockout.py       Lockout
    legacy_key.py    LegacyKey
"""

from omnia_infer_client.schemas.common import Scope

from omnia_infer.auth.legacy_key import LegacyKey
from omnia_infer.auth.lockout import Lockout
from omnia_infer.auth.token_holder import TokenHolder
from omnia_infer.auth.token_store import TokenStore

__all__ = ["LegacyKey", "Lockout", "Scope", "TokenHolder", "TokenStore"]
