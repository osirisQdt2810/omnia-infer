"""``UsageBooks``: written atomically and privately, read back the same, an unreadable file
starts empty; ``keep`` writes the ledger's books every so often."""

from __future__ import annotations

import asyncio
import json
import stat

from omnia_infer.inference.serving.ledger import TenantUsage
from omnia_infer.server.services.tenancy.books import UsageBooks
from tests.helpers import posix_only


def test_books_round_trip(tmp_path):
    books = UsageBooks(tmp_path / "state" / "usage.json")
    assert books.read() == {}
    written = {"a": {"2026-12-01": TenantUsage(3, 1, 10, 20, 5, {"concurrent": 2})},
               "b": {"2026-12-02": TenantUsage(requests=1)}}
    books.write(written)
    assert books.read() == written


@posix_only
def test_the_file_is_private(tmp_path):
    books = UsageBooks(tmp_path / "usage.json")
    books.write({})
    assert stat.S_IMODE(books.path.stat().st_mode) == 0o600


def test_an_unreadable_file_starts_empty(tmp_path):
    path = tmp_path / "usage.json"
    for text in ("{not json", "[]", json.dumps({"tenants": []}),
                 json.dumps({"tenants": {"a": {"day": 3}, "b": 4}})):
        path.write_text(text, encoding="utf-8")
        assert UsageBooks(path).read() in ({}, {"a": {}})


async def test_keep_writes_the_ledger_s_books_until_cancelled(tmp_path):
    class Ledger:
        def books(self):
            return {"a": {"2026-12-01": TenantUsage(requests=7)}}

    books = UsageBooks(tmp_path / "usage.json")
    task = asyncio.create_task(books.keep(Ledger(), every=0.01))
    for _ in range(100):
        await asyncio.sleep(0.01)
        if books.path.exists():
            break
    task.cancel()
    assert books.read()["a"]["2026-12-01"].requests == 7


async def test_a_save_waits_for_the_write_under_way_and_never_raises(tmp_path, monkeypatch):
    """The last write at shutdown starts only once a minute's write has finished (they share a
    file), and a disk that refuses it is logged, not raised (CodeRabbit, #58)."""
    import threading
    import time

    books = UsageBooks(tmp_path / "usage.json")
    order, real = [], books.write

    def slow(data):
        order.append(("start", threading.get_ident()))
        time.sleep(0.05)
        real(data)
        order.append(("end", threading.get_ident()))

    monkeypatch.setattr(books, "write", slow)
    first = asyncio.ensure_future(books.save({"a": {"2026-12-01": TenantUsage(requests=1)}}))
    await asyncio.sleep(0)
    assert await books.save({"a": {"2026-12-01": TenantUsage(requests=2)}})
    await first
    assert [step for step, _ in order] == ["start", "end", "start", "end"]
    assert books.read()["a"]["2026-12-01"].requests == 2

    def refused(data):
        raise OSError("no space left")

    monkeypatch.setattr(books, "write", refused)
    assert not await books.save({})


async def test_a_cancelled_keep_lets_its_write_finish_first(tmp_path):
    class Ledger:
        def books(self):
            return {"a": {"2026-12-01": TenantUsage(requests=3)}}

    books = UsageBooks(tmp_path / "usage.json")
    task = asyncio.create_task(books.keep(Ledger(), every=0))
    await asyncio.sleep(0.01)
    task.cancel()
    assert await books.save(Ledger().books())
    assert books.read()["a"]["2026-12-01"].requests == 3
