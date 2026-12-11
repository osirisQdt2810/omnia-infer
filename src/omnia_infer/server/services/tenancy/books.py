"""``UsageBooks``: ``state/usage.json``, what each tenant used per UTC day (D24), written from
the ledger every minute and at shutdown, read back at start (so today's daily allowance survives
a restart). Only under tenancy."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Mapping

from omnia_infer.inference.serving.ledger import TenantUsage

if TYPE_CHECKING:
    from omnia_infer.inference.serving.ledger import QuotaLedger

_LOG = logging.getLogger(__name__)


class UsageBooks:
    #: Days kept (the ledger drops older ones).
    KEEP_DAYS: ClassVar[int] = 31

    def __init__(self, path: Path) -> None:
        self.path = path
        #: One write at a time: a minute's write and the last one at shutdown share a file.
        self._writing = asyncio.Lock()

    def read(self) -> dict[str, dict[str, TenantUsage]]:
        """Every tenant's days as last written; nothing when there is no file (or one that
        cannot be read, which is logged)."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8") or "{}")
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            _LOG.warning("%s cannot be read (%s); the usage books start empty", self.path, exc)
            return {}
        tenants = data.get("tenants", {}) if isinstance(data, dict) else {}
        if not isinstance(tenants, dict):
            return {}
        return {tenant: {day: TenantUsage.of(usage) for day, usage in days.items()
                         if isinstance(usage, dict)}
                for tenant, days in tenants.items() if isinstance(days, dict)}

    def write(self, books: Mapping[str, Mapping[str, TenantUsage]]) -> None:
        """Replace the file at once (a 0600 file, written aside then moved in)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({"tenants": {tenant: {day: dataclasses.asdict(usage)
                                            for day, usage in sorted(days.items())}
                                   for tenant, days in sorted(books.items())}},
                      handle, indent=2)
        os.replace(tmp, self.path)

    async def save(self, books: Mapping[str, Mapping[str, TenantUsage]]) -> bool:
        """Write ``books`` off the loop, after any write still under way; whether it was
        written (a failure is logged, never raised: the books are worth less than a clean
        shutdown)."""
        async with self._writing:
            try:
                await asyncio.to_thread(self.write, books)
            except OSError as exc:
                _LOG.warning("the usage books cannot be written: %s", exc)
                return False
            return True

    async def keep(self, ledger: "QuotaLedger", every: float = 60.0) -> None:
        """Write ``ledger``'s books every ``every`` seconds, off the loop, until cancelled. A
        write under way when it is cancelled still finishes (and holds :meth:`save`'s turn
        until it has)."""
        while True:
            await asyncio.sleep(every)
            await asyncio.shield(asyncio.ensure_future(self.save(ledger.books())))
