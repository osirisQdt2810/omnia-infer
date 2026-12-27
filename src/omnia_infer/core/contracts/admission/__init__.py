"""Asking for a place, and every way of saying "not now".

    directory.py   The first question: which model does this request mean, and can it serve?
    flow.py        ``Flow``: who a request is for, as fair admission weighs it (D23).
    grant.py       ``Admission``: a place in one replica, asked for (``Ask``) and given (``Grant``).
    metering.py    ``RequestMeter``, ``MeterSource``: what the gateway records of one request
                   against its model.
    refusals.py    Every way of saying "not now": queue full, still loading, no memory.
"""
