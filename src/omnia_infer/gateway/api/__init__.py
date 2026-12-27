"""The public web address.

    app.py           Builds the web application that serves the public routes.
    dependencies.py  ``ApiDependencies``: ``Depends()`` for the token holder, and a per-route scope
                     check.
    telemetry.py     Gives every request a number, times it, and writes one log line.
    worker_app.py    The same for one gateway process of several; the rest it passes to the
                     coordinator.
    openai/          The public address, one folder per kind of thing sent or received.
    policy/          Who gets in.
    sound_alikes/    English words that sound alike, for pronunciation practice.
"""
