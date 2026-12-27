"""What ``SingleProcessGateway`` answers, byte for byte, over one scripted session
(``tests/fakes/identity.py``): the golden transcript was recorded on 0.17.0, before 0.18's
refactors, and ``[gateway] workers = 1`` must answer it exactly so (status, headers and body of
every answer; ``/metrics``, ``/admin/routes`` and ``/openapi.json`` with only their run-to-run
values masked).

Regenerate it only for a change meant to be visible, with ``OMNIA_INFER_UPDATE_GOLDEN=1``, and
review the diff."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx

from omnia_infer.server.bootstrap.container import Container
from omnia_infer.server.bootstrap.gateway.single.process import SingleProcessGateway
from tests.fakes.identity import TENANTS_TOML, IdentitySession

GOLDEN = Path(__file__).resolve().parent / "identity.golden.json"
UPDATE = os.environ.get("OMNIA_INFER_UPDATE_GOLDEN") == "1"


async def _transcript(root: Path, *, tenancy: bool) -> list[dict]:
    root.mkdir()
    if tenancy:
        (root / "config.toml").write_text(TENANTS_TOML, encoding="utf-8")
    container = Container(root)
    session = IdentitySession(container, tenancy=tenancy)
    await session.seed()
    try:
        app = SingleProcessGateway(container, host="127.0.0.1", port=0).app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            return await session.run(client)
    finally:
        await session.close()


async def test_one_process_answers_the_recorded_session_byte_for_byte(tmp_path):
    transcript = {"plain": await _transcript(tmp_path / "plain", tenancy=False),
                  "tenancy": await _transcript(tmp_path / "tenancy", tenancy=True)}
    text = json.dumps(transcript, indent=1, sort_keys=True) + "\n"
    if UPDATE:
        GOLDEN.write_text(text, encoding="utf-8")
    assert text == GOLDEN.read_text(encoding="utf-8")
