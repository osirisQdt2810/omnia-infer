"""How a separate gateway process reaches the coordinator.

    admission.py  ``LineAdmission``: how a gateway worker process asks for a place (0.18): at the
                  supervisor; the worker itself sends the request to the engine (D29).
    channel.py    The one connection all its questions go over.
    copies.py     Its own copies of the list of running models and of its allowances.
    relay.py      Passes on what is not its business, such as the admin pages.
    resolver.py   ``TableResolver``: where a gateway worker process resolves a request's model and
                  mode (a ``RequestResolver``, 0.18): from its route table when the table proves the
                  answer, else by asking the supervisor (``Resolve``), whose ``ModelResolver``
                  answers exactly as one process would.
"""
