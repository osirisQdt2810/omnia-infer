"""A gateway's quota side as another process would be one (D24): a :class:`QuotaGate` over a
:class:`RemoteQuotaSource`, flushing every ``--flush-seconds``, answering JSON lines.

``{"op": "admit", "tenant", "model"}`` is answered ``{"id"}`` or ``{"refused", "retry_after"}``;
``{"op": "end", "id", "usage"}`` ``{"ended"}``; ``{"op": "flush"}`` ``{"flushed": true}``;
``{"op": "stop"}`` ends it (exit 0). A 401 or a 404 from the ledger ends it with exit 2. The
secret comes from ``OMNIA_INFER_QUOTA_SECRET``.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import sys
from typing import Optional

import httpx

from omnia_infer.inference.serving.quota.gate import Admission, QuotaGate
from omnia_infer.inference.serving.quota.source import OverQuota, QuotaSource
from omnia_infer.inference.serving.quota.terms import (
    QUOTA_WIRE,
    LeaseReply,
    LeaseRequest,
    QuotaPaths,
)
from omnia_infer.inference.serving.quota.usage import Usage

SECRET_ENV = "OMNIA_INFER_QUOTA_SECRET"


class RemoteQuotaSource(QuotaSource):
    """The ledger over HTTP: ``POST <url>/omnia.quota.v1.Quota/Lease`` with the secret."""

    def __init__(self, url: str, secret: str) -> None:
        self.url = url.rstrip("/") + QuotaPaths.LEASE
        self.client = httpx.AsyncClient(timeout=5.0,
                                        headers={"Authorization": f"Bearer {secret}"})
        #: The ledger said 401 or 404: this gateway may not lease.
        self.refused = False

    async def lease(self, request: LeaseRequest) -> LeaseReply:
        response = await self.client.post(self.url, content=QUOTA_WIRE.dumps(request))
        if response.status_code in (401, 404):
            self.refused = True
        response.raise_for_status()
        return QUOTA_WIRE.loads(LeaseReply, response.content)


class GatewayProcess:
    def __init__(self, gate: QuotaGate) -> None:
        self.gate = gate
        self.admissions: dict[str, Admission] = {}
        self._ids = itertools.count(1)

    async def answer(self, line: dict) -> Optional[dict]:
        op = line.get("op")
        if op == "admit":
            try:
                admission = await self.gate.admit(line["tenant"], line.get("model", ""))
            except OverQuota as refused:
                return {"refused": refused.limit.value, "retry_after": refused.retry_after}
            key = str(next(self._ids))
            self.admissions[key] = admission
            return {"id": key}
        if op == "end":
            usage = line.get("usage") or {}
            self.admissions.pop(line["id"]).end(Usage(usage.get("prompt_tokens", 0),
                                                      usage.get("completion_tokens", 0)))
            return {"ended": line["id"]}
        if op == "flush":
            await self.gate.flush()
            return {"flushed": True}
        return None


async def run(url: str, gateway_id: str, secret: str, flush_seconds: float) -> int:
    source = RemoteQuotaSource(url, secret)
    gate = QuotaGate(source, gateway_id=gateway_id)
    gate.flush_seconds = flush_seconds
    process = GatewayProcess(gate)
    loop = asyncio.get_running_loop()
    flusher = asyncio.ensure_future(gate.run())
    try:
        while True:
            raw = await loop.run_in_executor(None, sys.stdin.readline)
            if not raw:
                return 0
            line = json.loads(raw)
            if line.get("op") == "stop":
                return 0
            reply = await process.answer(line)
            if source.refused:
                return 2
            if reply is not None:
                sys.stdout.write(json.dumps(reply) + "\n")
                sys.stdout.flush()
    finally:
        flusher.cancel()
        await source.client.aclose()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="quota_gateway")
    parser.add_argument("--url", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--flush-seconds", type=float, default=1.0)
    args = parser.parse_args(argv)
    # Not asyncio.run: its shutdown would wait for the thread still reading stdin.
    code = asyncio.new_event_loop().run_until_complete(
        run(args.url, args.id, os.environ.get(SECRET_ENV, ""), args.flush_seconds))
    sys.stdout.flush()
    os._exit(code)
