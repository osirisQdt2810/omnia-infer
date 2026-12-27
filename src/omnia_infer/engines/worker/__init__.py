"""What every engine-side process shares; it runs inside an engine's own environment.

    __main__.py      ``python -m omnia_infer.engines.worker <module>:<Class>``: the one entry point
    base.py          EngineWorker: one model in one process, the base of every kind's own
    run.py           the command line, the load, the server
    server.py        WorkerServer, RequestError: the stdlib HTTP front
    pinned_files.py  a pinned file fetched where a library would fetch its own
    espeak.py        Gives the espeak voice library a short enough path to its data.
"""
