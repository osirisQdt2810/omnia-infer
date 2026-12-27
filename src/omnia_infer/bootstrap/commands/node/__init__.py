"""The processes a node runs, each a subcommand of its own: the gateway, and those under it.

    serve.py        ServeCommand, DEFAULT_PORT: ``serve``, the gateway over this home's
                    installed models
    agent.py        AgentCommand, AgentProcess: ``agent``, one node agent process
                    (``serve --agents per-gpu`` starts one per GPU and one for the CPU)
    fake_engine.py  FakeEngineCommand, FakeEngineServer: ``fake-engine``, an engine with no
                    model behind it, for tests and conformance runs
    fake_cache.py   FakePrefixCache: the fake engine's prefix cache, publishing vLLM's KV
                    events
    gateway.py      GatewayCommand, GatewayWorkerProcess: ``gateway``, one gateway worker
                    process (``serve`` starts them when ``[gateway] workers`` > 1)
"""

from omnia_infer.bootstrap.commands.node.agent.command import AgentCommand, AgentProcess
from omnia_infer.bootstrap.commands.node.fake_engine.cache import FakePrefixCache
from omnia_infer.bootstrap.commands.node.fake_engine.command import (
    FakeEngineCommand,
    FakeEngineServer,
)
from omnia_infer.bootstrap.commands.node.gateway.command import (
    GatewayCommand,
    GatewayWorkerProcess,
)
from omnia_infer.bootstrap.commands.node.serve.command import DEFAULT_PORT, ServeCommand

__all__ = ["DEFAULT_PORT", "AgentCommand", "AgentProcess", "FakeEngineCommand", "FakeEngineServer",
           "FakePrefixCache", "GatewayCommand", "GatewayWorkerProcess", "ServeCommand"]
