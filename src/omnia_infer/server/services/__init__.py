"""Layer 4: the application layer — no FastAPI, no httpx in a signature anywhere here. Never
imports ``server.api``, ``server.bootstrap`` or ``cli``, not even under ``TYPE_CHECKING``.

    failures.py      the model and engine refusals, on ``core.errors.InferFailure``
    inference.py     InferenceService, ModelResolver, UpstreamCall, VoiceDirectory: ``/v1``
    installed_models.py  InstalledModels, ModeInstall: which models a request may name, in
                     which mode; their pools, built on first use
    pool_factory.py  WorkerPoolFactory, PendingRegistration: a resolved model -> a WorkerPool,
                     wired to launch
    metrics.py       GatewayMetrics: requests, their durations, refusals; the build's version;
                     GatewayProcessMetrics: a multi-process gateway's own
    agent_control.py AgentControl, AgentDenied: the agent protocol's calls (``--agents
                     per-gpu``), the secret checked, the bodies read and written; the route
                     table's Watch and (tenancy) the quota ledger's Lease
    admin/           the server's own resources
    jobs/            long work with progress and cancel
    tenancy/         who a request is for: tokens, tenants, their usage books and metrics
    gateway/         the gateway channel above serving (0.18): GatewayChannel (the
                     supervisor's end), TableResolver (a worker's resolver)
    speech/          the gateway's own speech services: SoundAlikeTable (1.3), and
                     TranscriptStreamSession, one live transcription (1.5)

This file imports nothing; import each module by its path.
"""
