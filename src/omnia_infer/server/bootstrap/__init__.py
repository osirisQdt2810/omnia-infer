"""Layer 6: how the process starts — wiring one home into a running gateway (§2.9).

    container.py  Container: the one composition root — a home -> every service
    runner.py     ServerRunner, ServerAlreadyRunning, StdinWatch, PORT_IN_USE, HOME_IN_USE:
                  HomeLock, the port check, the log format, then the gateway's shape
    listener.py   SideListener: one more app on a socket of its own, with TLS (the nodes'
                  listener, a node agent's data port)
    gateway/      the data plane's shapes (D27): Gateway, SingleProcessGateway,
                  MultiProcessGateway and the worker fleet
    gateway_workers/  GatewayWorker and its implementations, Python and the native Go worker
                  (1.1, D44), chosen once by GatewayWorkerSelector
    commands/     one Command class per ``omnia-infer`` subcommand

This file imports nothing, so ``omnia-infer --help`` stays cheap; import each module by its path.
"""
