"""``RouteReader``: a route-table reader as another process would be one (D20).

It keeps the last table it holds and replaces it on a new epoch, or on a higher version of the
same epoch; it routes with :class:`RouteChooser` over that table; it exits 2 on a 401 or a 404,
and on a connection it cannot make it tries again with a backoff, routing on its last table
meanwhile. The secret comes from ``OMNIA_INFER_ROUTE_SECRET``.

Its stdin and stdout carry JSON lines: ``{"op": "await", "epoch", "version"}`` is answered with
the table held (``{"epoch", "version"}``) once it is of that epoch at that version or newer;
``{"op": "route", "model", "mode", "body", "headers", "counts"}`` with ``{"key", "reason",
"epoch", "version"}`` (``key`` null for none; ``reason`` ``saturated`` for a refusal); and
``{"op": "stop"}`` ends it (exit 0).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Optional

import httpx

from omnia_infer.core.contracts.admission.refusals import Saturated
from omnia_infer.core.contracts.routing.routes import (
    ROUTING_WIRE,
    RoutePaths,
    RouteTableSnapshot,
    WatchRequest,
)
from omnia_infer.router import ReplicaCount, RouteChooser

SECRET_ENV = "OMNIA_INFER_ROUTE_SECRET"


class _Refused(Exception):
    """A 401 or a 404: this reader may not read the table."""


class _Meter:
    def __init__(self) -> None:
        self.reason = ""

    def routed(self, reason: str) -> None:
        self.reason = reason

    def prefix_chunks(self, matched: int, missed: int) -> None:
        pass

    def saturated(self, action: str) -> None:
        pass


class RouteReader:
    wait_seconds = 5.0

    def __init__(self, url: str, secret: str) -> None:
        self.url = url.rstrip("/") + RoutePaths.WATCH
        self.headers = {"Authorization": f"Bearer {secret}"}
        self.table = RouteTableSnapshot()
        self.choosers: dict[tuple[str, str], RouteChooser] = {}
        self.changed = asyncio.Event()

    def adopt(self, snapshot: RouteTableSnapshot) -> None:
        held = self.table
        if snapshot.epoch != held.epoch or snapshot.version > held.version:
            self.table = snapshot
            self.changed.set()
            self.changed = asyncio.Event()

    async def poll(self) -> None:
        """Raises _Refused: a 401 or a 404."""
        pause = 0.05
        async with httpx.AsyncClient(timeout=self.wait_seconds + 10) as client:
            while True:
                request = WatchRequest(self.table.epoch, self.table.version, self.wait_seconds,
                                       "route-reader")
                try:
                    response = await client.post(self.url, content=ROUTING_WIRE.dumps(request),
                                                 headers=self.headers)
                except httpx.TransportError:
                    await asyncio.sleep(pause)
                    pause = min(pause * 2, 1.0)
                    continue
                pause = 0.05
                if response.status_code in (401, 404):
                    raise _Refused(str(response.status_code))
                if response.status_code == 200:
                    self.adopt(ROUTING_WIRE.loads(RouteTableSnapshot, response.content))
                else:
                    await asyncio.sleep(pause)

    async def answer(self, line: dict) -> Optional[dict]:
        op = line.get("op")
        if op == "await":
            want = (line["epoch"], line["version"])
            while not (self.table.epoch == want[0] and self.table.version >= want[1]):
                await self.changed.wait()
            return {"epoch": self.table.epoch, "version": self.table.version}
        if op == "route":
            return self.route(line)
        return None

    def route(self, line: dict) -> dict:
        held = self.table
        routes = held.routes(line["model"], line["mode"])
        chooser = self.choosers.setdefault((line["model"], line["mode"]),
                                           RouteChooser(model=line["model"]))
        counts = {c["key"]: ReplicaCount(c["load"], c.get("waiting", 0),
                                         c.get("queue_full", False)) for c in line["counts"]}
        meter = _Meter()
        key = None
        if routes is not None:
            request = chooser.read(line["body"].encode("utf-8", "surrogatepass"),
                                   line["headers"]) if chooser.reads_body(routes) else None
            try:
                key = chooser.choose(routes, counts, request or chooser.read(b"", {}), meter)
            except Saturated:
                meter.reason = "saturated"
        return {"key": key, "reason": meter.reason, "epoch": held.epoch,
                "version": held.version}




async def run(url: str, secret: str) -> int:
    reader = RouteReader(url, secret)
    loop = asyncio.get_running_loop()
    poller = asyncio.ensure_future(reader.poll())
    try:
        while True:
            reading = loop.run_in_executor(None, sys.stdin.readline)
            done, _pending = await asyncio.wait({poller, reading},
                                                return_when=asyncio.FIRST_COMPLETED)
            if poller in done:
                try:
                    poller.result()
                except _Refused:
                    return 2
            raw = await reading
            if not raw:
                return 0
            line = json.loads(raw)
            if line.get("op") == "stop":
                return 0
            reply = await reader.answer(line)
            if reply is not None:
                sys.stdout.write(json.dumps(reply) + "\n")
                sys.stdout.flush()
    finally:
        poller.cancel()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="route_reader")
    parser.add_argument("--url", required=True)
    args = parser.parse_args(argv)
    # Not asyncio.run: its shutdown would wait for the thread still reading stdin.
    code = asyncio.new_event_loop().run_until_complete(
        run(args.url, os.environ.get(SECRET_ENV, "")))
    sys.stdout.flush()
    os._exit(code)
