"""Named access tokens: issued by an operator on this machine, stored only as hashes, revocable.

    Permission    one right a route needs (``infer.text``, ``models.manage``, ...)
    GRANTS        what each scope name grants: ``use`` and ``admin`` exactly their 0.15 rights
                  (and ``infer.ocr``, a kind 1.6 added), each permission's own name itself
    TokenHolder   who presented a token, what it may do (its scopes) and its tenant
    TokenStore    ``state/tokens.json``: issue, verify, rotate, revoke, adopt, set (and, over
                  ``state/node_tokens.json``, the nodes' own)

The gateway is reachable from the internet (through ngrok), so a token is the whole boundary.
That is acceptable because a token can only be MADE here, by someone with a shell on this box
and read access to this directory — and it is made safe by four properties:

* **Random and long** — 32 bytes from ``secrets``; guessing is not a strategy, and the lockout
  (``gateway/api/policy/limits.py``) stops anyone trying at scale.
* **Stored as SHA-256 only.** ``tokens.json`` never holds a usable token; the plaintext is
  printed once, at issue, and nowhere else. Reading the file grants nothing.
* **Named, one per client**, so a leaked one is revoked without disturbing the others.
* **Revocation is immediate**: the file is re-read whenever it changes, no restart needed.

Rotation issues a new token under the same name; the old one keeps working until its grace
period ends, so a client (or a node reading its token file) can change over without a gap.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

from omnia_infer.client.schemas.values import Scope


class Permission(str, enum.Enum):
    """One right a route needs (``ScopePolicy``'s table names one per route)."""

    INFER_TEXT = "infer.text"
    INFER_AUDIO = "infer.audio"
    INFER_IMAGE = "infer.image"
    INFER_EMBEDDINGS = "infer.embeddings"
    #: Text read off a page (1.6).
    INFER_OCR = "infer.ocr"
    MODELS_READ = "models.read"
    #: Warm, stop and the idle/queue settings: what ``use`` could always do to models.
    MODELS_OPERATE = "models.operate"
    #: Prepare, fetch and remove models, cancel jobs.
    MODELS_MANAGE = "models.manage"
    #: The cluster's views (nodes, routes, tenants), and any route the table does not name.
    CLUSTER_ADMIN = "cluster.admin"


_USE = frozenset({Permission.INFER_TEXT, Permission.INFER_AUDIO, Permission.INFER_IMAGE,
                  Permission.INFER_EMBEDDINGS, Permission.INFER_OCR, Permission.MODELS_READ,
                  Permission.MODELS_OPERATE})
#: A scope name -> what it grants. ``use`` and ``admin`` keep exactly their 0.15 rights (``use``
#: also reads pages, 1.6: a new kind's right, as its old ones were); each
#: permission's own name grants itself; a name not here grants nothing.
GRANTS: Mapping[str, frozenset[Permission]] = {
    Scope.USE.value: _USE,
    Scope.ADMIN.value: frozenset(Permission),
    **{p.value: frozenset({p}) for p in Permission},
}
#: What a tenant may be called (``[tenants]``' own rule: a metric label and a TOML key).
_TENANT = re.compile(r"[A-Za-z0-9._-]{1,64}")


@dataclasses.dataclass(frozen=True)
class TokenHolder:
    name: str
    #: Scope names as written (``use``, ``admin``, or permission names).
    scopes: frozenset = dataclasses.field(default_factory=lambda: frozenset({Scope.USE.value}))
    #: Its entry's ``tenant``; "" when it has none (its tenant is then its name).
    tenant_field: str = ""

    @property
    def admin(self) -> bool:
        return self.permits(Permission.CLUSTER_ADMIN)

    @property
    def tenant(self) -> str:
        """The tenant it belongs to: its ``tenant`` field, else its own name."""
        return self.tenant_field or self.name

    def permits(self, permission: Permission) -> bool:
        return any(permission in GRANTS.get(scope, frozenset()) for scope in self.scopes)


_TOKEN_BYTES = 32
PREFIX = "omnia-"


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class TokenStore:
    """The set of live tokens, backed by a 0600 JSON file of hashes."""

    def __init__(self, path: Path, *, clock: Callable[[], float] = time.time) -> None:
        """``clock``: the wall clock a rotated token's grace period is read on."""
        self._path = path
        self._clock = clock
        self._mtime: Optional[tuple] = None
        self._entries: list[dict] = []

    def _load(self) -> list[dict]:
        try:
            st = self._path.stat()
        except FileNotFoundError:
            self._mtime, self._entries = None, []
            return self._entries
        mtime = (st.st_mtime_ns, st.st_ino, st.st_size)
        if mtime != self._mtime:
            data = json.loads(self._path.read_text(encoding="utf-8") or "{}")
            self._entries = list(data.get("tokens", []))
            self._mtime = mtime
        return self._entries

    def names(self) -> list[dict]:
        """Each token's name, when it was made, its scopes and (only when it has one) its
        tenant."""
        rows = []
        for e in self._load():
            row = {"name": e["name"], "created": e.get("created", ""),
                   "scopes": list(e.get("scopes", []))}
            if e.get("tenant"):
                row["tenant"] = e["tenant"]
            rows.append(row)
        return rows

    def verify(self, presented: str) -> Optional[TokenHolder]:
        """Who holds the token ``presented``, or None."""
        if not presented:
            return None
        digest = _digest(presented)
        match = None
        now = self._clock()
        for entry in self._load():
            # Every entry is compared, not stopping at the first hit, so timing does not tell
            # where in the list a token sits.
            current = secrets.compare_digest(digest, entry["sha256"])
            previous = secrets.compare_digest(digest, entry.get("previous_sha256", "")) \
                and now < entry.get("previous_until", 0)
            if current or previous:
                scopes = frozenset(entry.get("scopes", [Scope.USE.value]))
                match = TokenHolder(entry["name"], scopes or frozenset({Scope.USE.value}),
                                    entry.get("tenant", ""))
        return match

    def _save(self, entries: list[dict]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({"tokens": entries}, handle, indent=2)
        os.replace(tmp, self._path)
        self._mtime = None

    def issue(self, name: str, *, admin: bool = False, scopes: Sequence[str] = (),
              tenant: str = "") -> str:
        """Create a token called ``name`` (with the ``admin`` scope when asked, and any other
        ``scopes``; in ``tenant``'s group when one is named); return its plaintext — the only
        time it exists.

        Raises:
            ValueError: no name, a name already taken, a scope :data:`GRANTS` does not know, or
                a tenant name outside ``[A-Za-z0-9._-]{1,64}``.
        """
        name = name.strip()
        if not name:
            raise ValueError("a token needs a name (who or what it is for)")
        self._check(scopes, tenant)
        entries = self._load()
        if any(e["name"] == name for e in entries):
            raise ValueError(f"there is already a token called {name!r}; revoke it first")
        token = PREFIX + secrets.token_urlsafe(_TOKEN_BYTES)
        self._save(entries + [self._entry(name, token, admin, scopes, tenant)])
        return token

    def adopt(self, name: str, token: str, *, admin: bool = False, scopes: Sequence[str] = (),
              tenant: str = "") -> None:
        """Record an EXISTING token under ``name`` (a client's own, or the old single key).
        Adopting the same token under the same name again adds ``admin`` and ``scopes``, and
        sets ``tenant`` when one is named.

        Raises:
            ValueError: ``name`` holds another token, or the token is held under another name;
                a scope or tenant as :meth:`issue` refuses.
        """
        self._check(scopes, tenant)
        entries = self._load()
        digest = _digest(token)
        for entry in entries:
            same_name, same_token = entry["name"] == name, entry["sha256"] == digest
            if same_name and same_token:
                wanted = {*scopes, *([Scope.ADMIN.value] if admin else [])}
                # An entry with no scopes is ``use``: adding a permission keeps that.
                held = entry.get("scopes") or ([Scope.USE.value] if scopes else [])
                changed = False
                if not wanted <= set(held):
                    entry["scopes"] = sorted({*held, *wanted})
                    changed = True
                if tenant and entry.get("tenant") != tenant:
                    entry["tenant"] = tenant
                    changed = True
                if changed:
                    self._save(entries)
                return
            if same_name:
                raise ValueError(f"there is already a token called {name!r}; revoke it first")
            if same_token:
                raise ValueError(f"that token is already adopted as {entry['name']!r}")
        self._save(entries + [self._entry(name, token, admin, scopes, tenant)])

    def set(self, name: str, *, scopes: Optional[Sequence[str]] = None,
            tenant: Optional[str] = None) -> None:
        """Change ``name``'s scopes (an empty list: ``use`` again) and/or its tenant ("": its
        own name again); effective on the gateway's next request.

        Raises:
            ValueError: there is no token called ``name``; a scope or tenant as :meth:`issue`
                refuses.
        """
        self._check(scopes or (), tenant or "")
        entries = self._load()
        entry = next((e for e in entries if e["name"] == name), None)
        if entry is None:
            raise ValueError(f"there is no token called {name!r}")
        if scopes is not None:
            if scopes:
                entry["scopes"] = sorted(set(scopes))
            else:
                entry.pop("scopes", None)
        if tenant is not None:
            if tenant:
                entry["tenant"] = tenant
            else:
                entry.pop("tenant", None)
        self._save(entries)

    @staticmethod
    def _check(scopes: Sequence[str], tenant: str) -> None:
        unknown = sorted(set(scopes) - set(GRANTS))
        if unknown:
            raise ValueError(f"unknown scope(s) {', '.join(unknown)}; known: "
                             f"{', '.join(GRANTS)}")
        if tenant and not _TENANT.fullmatch(tenant):
            raise ValueError(f"a tenant is 1 to 64 letters, digits and '._-', not {tenant!r}")

    @staticmethod
    def _entry(name: str, token: str, admin: bool, scopes: Sequence[str] = (),
               tenant: str = "") -> dict:
        entry = {"name": name, "sha256": _digest(token), "created": time.strftime("%F %T")}
        if admin and not scopes:
            entry["scopes"] = [Scope.ADMIN.value]
        elif scopes:
            entry["scopes"] = sorted({*scopes, *([Scope.ADMIN.value] if admin else [])})
        if tenant:
            entry["tenant"] = tenant
        return entry

    def rotate(self, name: str, *, grace_seconds: float) -> str:
        """Issue ``name`` a new token, keeping its scopes; the old one stays valid for
        ``grace_seconds``. The new plaintext, the only time it exists.

        Raises:
            ValueError: there is no token called ``name``, or (with a grace period) its last
                rotation's old token is still in its own: it would lose it early. A rotation
                with no grace may always go ahead.
        """
        entries = self._load()
        entry = next((e for e in entries if e["name"] == name), None)
        if entry is None:
            raise ValueError(f"there is no token called {name!r}")
        left = entry.get("previous_until", 0) - self._clock()
        if grace_seconds > 0 and left > 0:
            raise ValueError(f"{name!r} was rotated less than its grace ago: its old token works "
                             f"{left / 60:.0f} more minute(s); wait, or rotate with no grace")
        token = PREFIX + secrets.token_urlsafe(_TOKEN_BYTES)
        entry["previous_sha256"], entry["sha256"] = entry["sha256"], _digest(token)
        entry["previous_until"] = self._clock() + grace_seconds
        self._save(entries)
        return token

    def revoke(self, name: str) -> bool:
        """Remove ``name``; effective on the gateway's next request. False if unknown."""
        entries = self._load()
        kept = [e for e in entries if e["name"] != name]
        if len(kept) == len(entries):
            return False
        self._save(kept)
        return True


def refusal(name: str, needed: Permission) -> str:
    """Why a token is refused ``needed``: 0.15's words for what only ``admin`` grants."""
    if needed not in GRANTS["use"]:
        return ("this token may use the server but not change it; an admin token can "
                "(omnia-infer token issue <name> --admin)")
    return (f"this token lacks the {needed.value} scope (omnia-infer token set {name} "
            f"--scope {needed.value})")
