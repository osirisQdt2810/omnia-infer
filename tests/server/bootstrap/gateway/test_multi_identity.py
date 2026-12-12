"""``MultiProcessGateway`` at N = 2 answers the recorded session (``tests/fakes/identity.py``,
the golden recorded on 0.17) as one process does: every status and body the same, and
``/metrics`` the same once the workers' registries are summed in (each sample the golden holds,
equal; the multi-process families besides). Two real worker processes on a real shared socket,
each request on a connection of its own (so either worker may take it); the supervisor in this
loop."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from tests.fakes.gateway_cluster import FakeGatewayCluster
from tests.fakes.identity import TENANTS_TOML, IdentitySession, Transcript

GOLDEN = Path(__file__).resolve().parent / "identity.golden.json"
pytestmark = pytest.mark.timeout(300)


async def _transcript(root: Path, *, tenancy: bool) -> list[dict]:
    cluster = FakeGatewayCluster(root, workers=2, config=TENANTS_TOML if tenancy else "")
    session = IdentitySession(cluster.container, tenancy=tenancy)
    await session.seed()
    try:
        async with cluster:
            async with cluster.client(limits=httpx.Limits(max_keepalive_connections=0)) as client:
                return await session.run(client)
    finally:
        await session.close()


@pytest.mark.parametrize("name", ["plain", "tenancy"])
async def test_two_workers_answer_the_recorded_session_as_one_process(tmp_path, name):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))[name]
    transcript = await _transcript(tmp_path / name, tenancy=name == "tenancy")
    assert [e["name"] for e in transcript] == [e["name"] for e in golden]
    for ours, theirs in zip(transcript, golden, strict=True):
        assert ours["status"] == theirs["status"], ours["name"]
        if ours["name"] == "metrics":
            summed = Transcript.samples(ours["body"])
            expected = Transcript.samples(theirs["body"])
            assert {k: summed.get(k) for k in expected} == expected
        else:
            assert ours["body"] == theirs["body"], ours["name"]
