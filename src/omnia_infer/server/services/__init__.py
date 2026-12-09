"""Layer 4: the application layer — no FastAPI, no httpx in a signature anywhere here. Never
imports ``server.api``, ``server.bootstrap`` or ``cli``, not even under ``TYPE_CHECKING``.

    failures.py      the model and engine refusals, on ``core.errors.InferFailure``
    inference.py     InferenceService, ModelResolver, UpstreamCall, VoiceDirectory: ``/v1``
    installed_models.py  InstalledModels, ModeInstall: which models a request may name, in
                     which mode; their pools, built on first use
    tokens.py        TokenStore, TokenHolder: named, scoped access tokens
    pool_factory.py  WorkerPoolFactory: a resolved model -> a WorkerPool, wired to launch
    metrics.py       GatewayMetrics: requests, their durations, refusals; the build's version
    agent_control.py AgentControl, AgentDenied: the agent protocol's calls (``--agents
                     per-gpu``), the secret checked, the bodies read and written
    admin/           the server's own resources
    jobs/            long work with progress and cancel

This file imports nothing; import each module by its path.
"""
