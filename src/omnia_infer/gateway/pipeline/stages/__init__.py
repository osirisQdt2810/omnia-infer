"""The steps of the pipeline, one file each, in the order a request takes them.

    resolve.py   Which model it means, and in which mode.
    quota.py     Whether its tenant may ask now (only with ``[tenants]``).
    account.py   What the reply used, told to whoever wants to know.
    dispatch.py  A place in one replica, and the request sent there.
"""
