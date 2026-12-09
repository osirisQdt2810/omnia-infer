"""Fakes for the node-agent seam, beside the tests that use them (no ``test_*.py`` here).

    engine.py         FakeEngine: an engine whose replica is a fake engine server process
    engine_server.py  FakeEngineServer: a stdlib OpenAI-compatible server with vLLM's gauges,
                      in a thread or as a process (``python -m tests.fakes.engine_server``)
    agent.py          FakeAgent: a NodeAgent in memory that records every command

Imports nothing, so the engine server's process loads only the stdlib.
"""
