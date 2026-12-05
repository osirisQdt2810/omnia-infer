"""The OpenAI-compatible gateway.

    app.py             GatewayApp, create_app: the parts put together into one FastAPI app
    settings.py        RuntimeSettings: what a client may change while it runs (the idle timeout)
    error_response.py  ErrorResponse: the one error body every route answers with
    access/            who may call it: the guard, tokens, the legacy key, the lockout
    routes/            the HTTP routes, one router per area
    serving/           the models it serves: the gateway, the manager, where each one starts
    setup/             the setup API: a managed home's mode and models, chosen over HTTP
"""
