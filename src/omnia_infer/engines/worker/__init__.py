"""What every engine-side process shares; it runs inside an engine's own environment.

    __main__.py       ``python -m omnia_infer.engines.worker <module>:<Class>``: the one entry point
    base.py           EngineWorker: one model in one process, the base of every kind's own
    run.py            the command line, the load, the server
    server.py         WorkerServer, WorkerApi, RequestError: HTTP, with the stdlib alone
    live_sessions.py  LiveSessions: recordings followed while they are made, chunk by chunk
    assets/           What engines of several kinds need for their files.
    runtimes/         What engines of several kinds need of the runtime they run on.
"""
