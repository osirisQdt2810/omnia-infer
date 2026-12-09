"""``RemoteAgent`` keeps ``NodeAgent``'s contract: ``test_node.py``'s suite, run here over a
directory whose one agent (``EchoAgent``) answers its commands in memory, and the coordinator's
own ``Worker`` as the replica's handle."""

from __future__ import annotations

import pytest

from omnia_infer.inference.agents.coordinator import AgentDirectory, RemoteAgent
from omnia_infer.inference.serving.replicas.worker import Worker
from tests.fakes.echo_agent import EchoAgent
from tests.inference.agents.test_node import (  # noqa: F401 - collected here, over RemoteAgent
    CARD,
    test_an_unknown_slice_is_a_key_error,
    test_drain_and_undrain_are_idempotent,
    test_load_starts_the_replica_and_says_launched_first,
    test_loading_an_unknown_replica_raises,
    test_reads_return_the_declared_values,
    test_unload_is_idempotent,
    test_unloading_an_unknown_replica_does_nothing,
)


@pytest.fixture
async def agent(tmp_path):
    directory = AgentDirectory(poll_seconds=0.05)
    worker = Worker("m", lambda port, device, offload: None, 0, tmp_path)
    async with EchoAgent(directory, [CARD], agent_id="nvidia-0"):
        yield (RemoteAgent(directory, slices=("nvidia",), workers=lambda: [worker]),
               worker.replica_id)
