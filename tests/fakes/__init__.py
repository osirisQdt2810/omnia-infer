"""Fakes for the node-agent seam, beside the tests that use them (no ``test_*.py`` here).

    engine.py         FakeEngine: an engine whose replica is a fake engine server process
    engine_server.py  FakeEngineServer: a stdlib OpenAI-compatible server with vLLM's gauges,
                      in a thread or as a process (``python -m tests.fakes.engine_server``)
    listener.py       Listener: the HTTP server under it, which asks no DNS when it starts
    runs.py           FakeRun, FakeHost: a replica's run with no process behind it
    agent.py          FakeAgent: a NodeAgent in memory that records every command
    nodes.py          NodeCluster, Certificates: other machines' agents over TLS, each a real
                      process with its own home, token and fault proxies (trustme's CA)

Imports nothing, so the engine server's process loads only the stdlib.
"""
