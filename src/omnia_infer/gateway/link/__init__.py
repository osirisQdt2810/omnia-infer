"""How a separate gateway process reaches the coordinator.

    admission.py  ``LineAdmission``: how a gateway worker process asks for a place (0.18): at the
                  supervisor; the worker itself sends the request to the engine (D29).
    channel.py    The one connection all its questions go over.
    copies.py     Its own copies of the list of running models and of its allowances.
    directory.py  ``LineModels``: which model a request means (0.18): from the worker's own copy of
                  the route table when that proves the answer, else asked of the supervisor.
    relay.py      Passes on what is not its business, such as the admin pages.
"""
