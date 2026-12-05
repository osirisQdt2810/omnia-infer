"""The single key of the first version, ``state/api-key.txt``.

Tokens are issued and checked by ``tokens.py``. Before named tokens existed, a deployment had one
key, in ``state/api-key.txt``. Where that file exists it is adopted as the token ``legacy``, so
clients configured with it keep working until it is revoked. A new install gets no such key:
every token it accepts is one somebody issued.
"""

from __future__ import annotations

import stat
from pathlib import Path


class LegacyKey:
    """The first version's key file."""

    #: The name the first version's key carries in the token store.
    TOKEN_NAME = "legacy"

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def read(self) -> str:
        """The first version's key, or "" where there is none (a new install, or it was retired).

        A file looser than ``0600`` is narrowed: on a machine with other users, a world-readable
        key file is the same as no key. A blank file is no key — a truncated file must not become
        an empty key that then matches a request presenting none.
        """
        if not self.path.is_file():
            return ""
        key = self.path.read_text(encoding="utf-8").strip()
        if key:
            self._harden()
        return key

    def retire(self) -> bool:
        """Delete the first version's key file; True if there was one.

        Revoking ``legacy`` has to do this too. The gateway adopts the file at every start, so a
        revocation that left the file behind would be undone by the next restart.
        """
        try:
            self.path.unlink()
        except FileNotFoundError:
            return False
        return True

    def _harden(self) -> None:
        """Narrow an existing key file to 0600 if it is looser than that."""
        mode = self.path.stat().st_mode
        if mode & (stat.S_IRWXG | stat.S_IRWXO):
            self.path.chmod(0o600)
