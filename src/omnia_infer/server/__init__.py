"""Grouping: the gateway's application, HTTP and wiring.

    services/    L4 · the application layer; no FastAPI, no httpx in a signature
    api/         L5 · HTTP only
    bootstrap/   L6 · how the process starts: the Container, the runner, the commands
"""
