"""The OpenAI-compatible gateway.

    app.py       create_app: the HTTP routes and the one middleware that checks tokens
    settings.py  RuntimeSettings: what a client may change while it runs (the idle timeout)
    access/      who may call it: tokens, the legacy key, the lockout
    serving/     the models it serves: the manager, and where each one starts
"""
