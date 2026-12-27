"""What every engine-side process shares; it runs inside an engine's own environment.

    __main__.py  ``python -m omnia_infer.engines.worker <module>:<Class>``: the one entry point
    base.py      EngineWorker: one model in one process, the base of every kind's own
    run.py       the command line, the load, the server
    server.py    WorkerServer, Front, RequestError: HTTP, with the stdlib alone
    assets/      Files an engine needs beside its own code.
"""
