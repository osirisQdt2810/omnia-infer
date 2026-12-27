"""The same questions as messages, for a gateway in a process of its own.

    fairness.py    Fair admission within one replica's waiting room (D23): stdlib only.
    forwarding.py  ``ForwardedRequest``: what of a client's request reaches an engine, the same
                   wherever it is sent from (the coordinator's own ``Worker.send``, or a gateway
                   worker process's ``ReplicaSender``, 0.18).
    frames.py      The four messages every request needs, written by hand because speed matters.
    messages.py    Every message, and what is in it.
    directory.py   The first question: which model does this request mean, and can it serve?
    metering.py    ``RequestMeter``, ``MeterSource``: what the gateway records of one request
                   against its model.
    refusals.py    Every way of saying "not now": queue full, still loading, no memory.
"""
