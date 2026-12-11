"""The worker side of ``omnia.gateway.v1``, run against a gateway worker EXECUTABLE (D16's swap
test): the cluster's first three guarantees (no engine past its slots, exactly the requests
beyond every room refused, a quiet tenant served in its fair turn and never refused), each over
three worker processes started by the supervisor as ``contracts/omnia/gateway/v1/PROCESS.md``
says. The worker is whatever ``OMNIA_INFER_GATEWAY_COMMAND`` names (a JSON argv prefix), else
omnia-infer's own (``python -m omnia_infer``), named that way: the Python worker passes this
suite as an external process on every CI leg, and so must any other (a native gateway, 1.x).
"""

from __future__ import annotations

import json
import os
import sys

import pytest

from omnia_infer.server.bootstrap.commands.node.gateway import COMMAND_ENV
from tests.server.bootstrap.gateway import test_gateway_cluster as cluster_suite

pytestmark = pytest.mark.timeout(300)


@pytest.fixture(autouse=True)
def gateway_command(monkeypatch):
    """The executable under test: the outside's, else this Python's ``-m omnia_infer``."""
    monkeypatch.setenv(COMMAND_ENV, os.environ.get(COMMAND_ENV) or json.dumps(
        [sys.executable, "-m", "omnia_infer"]))


cluster = cluster_suite.cluster


async def test_no_engine_ever_holds_more_than_its_slots(cluster):
    await cluster_suite.test_no_engine_ever_holds_more_than_its_slots(cluster)


async def test_exactly_the_requests_beyond_every_room_are_refused(cluster):
    await cluster_suite.test_exactly_the_requests_beyond_every_room_are_refused(cluster)


async def test_a_quiet_tenant_takes_noisy_places_and_is_served_next(cluster):
    await cluster_suite.test_a_quiet_tenant_takes_noisy_places_and_is_served_next(cluster)
