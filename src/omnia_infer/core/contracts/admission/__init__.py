"""Asking for a place, and every way of saying "not now".

    directory.py   The first question: which model does this request mean, and can it serve?
    flow.py        ``Flow``: who a request is for, as fair admission weighs it (D23).
    forwarding.py  ``ForwardedRequest``: what of a client's request reaches an engine, the same
                   wherever it is sent from (the coordinator's own ``Replica.send``, or a gateway
                   worker process's ``ReplicaSender``, 0.18).
    metering.py    ``RequestMeter``, ``MeterSource``: what the gateway records of one request
                   against its model.
    refusals.py    Every way of saying "not now": queue full, still loading, no memory.
"""
