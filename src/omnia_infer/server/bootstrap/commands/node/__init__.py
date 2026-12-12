"""The processes a node runs under the gateway, each a subcommand of its own.

    agent.py        AgentCommand, AgentProcess: ``agent``, one node agent process
                    (``serve --agents per-gpu`` starts one per GPU and one for the CPU)
    fake_engine.py  FakeEngineCommand, FakeEngineServer: ``fake-engine``, an engine with no
                    model behind it, for tests and conformance runs
    fake_cache.py   FakePrefixCache: the fake engine's prefix cache, publishing vLLM's KV
                    events
    gateway.py      GatewayCommand, GatewayWorkerProcess: ``gateway``, one gateway worker
                    process (``serve`` starts them when ``[gateway] workers`` > 1)
"""

from omnia_infer.server.bootstrap.commands.node.agent import AgentCommand, AgentProcess
from omnia_infer.server.bootstrap.commands.node.fake_cache import FakePrefixCache
from omnia_infer.server.bootstrap.commands.node.fake_engine import (
    FakeEngineCommand,
    FakeEngineServer,
)
from omnia_infer.server.bootstrap.commands.node.gateway import (
    GatewayCommand,
    GatewayWorkerProcess,
)

__all__ = ["AgentCommand", "AgentProcess", "FakeEngineCommand", "FakeEngineServer",
           "FakePrefixCache", "GatewayCommand", "GatewayWorkerProcess"]
