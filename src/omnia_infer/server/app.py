"""The gateway: an OpenAI-compatible HTTP front for the configured models.

Every path but ``/health`` needs a token, checked in ONE place, a middleware that runs before
any route, so no route can forget it. A request that is authorised may start its model (lazily,
on a free device); nothing unauthorised ever can. What a client may rely on:
https://github.com/osirisQdt2810/omnia/blob/main/docs/guidance/local-server/server-contract.md
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from omnia_infer import __version__
from omnia_infer.config import AppConfig
from omnia_infer.devices import DeviceError, DeviceProbe
from omnia_infer.engines import Engine, EngineBusy
from omnia_infer.forms import MAX_BODY_BYTES, FormError, MultipartForm, read_capped
from omnia_infer.managed import (
    Capabilities,
    Installer,
    LlamaCppBuilds,
    ManagedHome,
    ModelCatalog,
    PinnedFetch,
)
from omnia_infer.server.access import auth
from omnia_infer.server.access.lockout import Lockout
from omnia_infer.server.access.tokens import TokenStore
from omnia_infer.server.serving.gateway import Gateway
from omnia_infer.server.serving.manager import ModelManager
from omnia_infer.server.setup import SetupRefused, SetupService

#: The only paths answered without a token. Matched exactly: "/health/" is not one of them.
OPEN_PATHS = frozenset({"/health"})
#: The kind of model each first /v1 segment is for; anything else is text.
_KINDS = {"images": "image", "audio": "stt"}
#: ``_json``'s "no default given".
_EMPTY = object()
#: Hop-by-hop headers a proxy must not copy through, plus the ones httpx sets itself.
_SKIP_HEADERS = {"host", "content-length", "connection", "transfer-encoding", "accept-encoding"}


def _error(status: int, message: str, kind: str, headers: Optional[dict] = None) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status,
                        headers=headers)


def _client(request: Request) -> str:
    """Who is asking, for the lockout.

    Behind ngrok every request arrives from loopback, so the address comes from X-Forwarded-For:
    the LAST hop across ALL such headers. ngrok forwards the client's own header untouched and
    adds its own as a SECOND header — earlier hops are whatever the client chose to send, and
    keying on them would let a guesser dodge the lockout by sending a new one each time.
    """
    hops = [h.strip() for v in request.headers.getlist("x-forwarded-for") for h in v.split(",")]
    hops = [h for h in hops if h]
    if hops:
        return hops[-1]
    return request.client.host if request.client else "unknown"


def create_app(config: AppConfig, probe: Optional[DeviceProbe] = None) -> FastAPI:
    home = ManagedHome(config.home)
    # A home 0.3's init set up has no [managed] table yet: it is managed all the same, and the
    # setup API writes one the first time it changes it.
    legacy = home.legacy_selection(config, frozenset(
        pin.id for pin in ModelCatalog().of_kind("text")))
    if legacy is not None:
        config = dataclasses.replace(config, managed=legacy)
    gateway = Gateway(config, probe)
    setup = SetupService(gateway, home, capabilities=lambda: Capabilities.here(home),
                         installer=lambda: _installer(home))
    tokens = TokenStore(config.paths.tokens_file)
    legacy = auth.read_legacy_key(config.paths.legacy_key_file)
    if legacy:
        with contextlib.suppress(ValueError):  # held under another name: that one stands
            tokens.adopt(auth.LEGACY_TOKEN, legacy)
    lockout = Lockout()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        gateway.start()
        try:
            yield
        finally:
            # A setup job first: left running, it would swap in and start models after the
            # gateway had stopped them. Then never leave a device held by a gateway going away.
            await setup.shutdown()
            await gateway.shutdown()

    # No schema and no docs pages: no client needs them, and they would be one more route to
    # keep behind the token.
    app = FastAPI(title="omnia-infer", version=__version__, lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    app.state.gateway, app.state.setup = gateway, setup
    app.state.tokens, app.state.lockout = tokens, lockout

    @app.middleware("http")
    async def _guard(request: Request, call_next):
        """Let a request in or not: the one place that decides, and the lockout's one witness.

        The lockout records THIS decision: a missing or wrong token is a failure, a good one a
        success, an open path neither. Guessed from status codes instead, any path answering
        below 400 without a token (FastAPI's docs, the 307 for "/health/") cleared a guesser's
        count, and interleaving one made guessing free. A good token without the scope a route
        needs is a 403 from that route, and counts as a success here: it was no guess.
        """
        client = _client(request)
        left = lockout.blocked(client)
        if left:
            return _error(429, "too many wrong tokens; try again later", "locked",
                          {"Retry-After": str(int(left) + 1)})
        if request.url.path in OPEN_PATHS:
            return await call_next(request)
        presented = auth.presented_key(request.headers.get("authorization"),
                                       request.headers.get("x-api-key"))
        holder = tokens.verify(presented)
        if holder is None:
            lockout.failed(client)
            # The same body whether the key was missing, malformed or wrong.
            return _error(401, "invalid or missing API key", "unauthorized",
                          {"WWW-Authenticate": "Bearer"})
        lockout.succeeded(client)
        request.state.holder = holder
        return await call_next(request)

    def _forbidden(request: Request) -> Optional[JSONResponse]:
        """A 403 for a token that may use the server but not change it; None for an admin."""
        if request.state.holder.admin:
            return None
        return _error(403, "this token may use the server but not change it; an admin token "
                           "can (omnia-infer token issue <name> --admin)", "forbidden")

    @app.get("/health")
    async def health() -> JSONResponse:
        """Liveness only: no token, and nothing in it worth having."""
        return JSONResponse({"ok": True})

    @app.get("/status")
    async def status() -> JSONResponse:
        """Every model's state, the devices, and the idle timeout in force."""
        try:
            devices = [d.to_dict() for d in gateway.probe.effective_devices()]
        except DeviceError as exc:
            devices = [{"error": str(exc)}]
        return JSONResponse({"models": gateway.manager.status(), "devices": devices,
                             "idle_timeout_minutes": gateway.settings.idle_timeout_minutes,
                             "time": time.strftime("%F %T")})

    @app.get("/capabilities")
    async def capabilities(request: Request) -> JSONResponse:
        """What this machine can run as a managed install: each mode, why not where it cannot,
        the models per kind and mode, what is served, and whether this token may change it.
        Probing runs tools (nvidia-smi), so off the event loop."""
        admin = request.state.holder.admin
        report = await asyncio.to_thread(lambda: Capabilities.here(home).report(
            current_mode=gateway.mode, admin=admin, mode_error=gateway.mode_error,
            served=gateway.config))
        return JSONResponse(report)

    @app.get("/setup")
    async def get_setup() -> JSONResponse:
        """What is served, and the last setup job: a client polls this while one runs."""
        return JSONResponse(setup.status())

    @app.put("/setup")
    async def put_setup(request: Request) -> JSONResponse:
        """Choose the mode and models (an admin token): 202 and the job, or the refusal."""
        refused = _forbidden(request)
        if refused is not None:
            return refused
        try:
            return JSONResponse(await setup.request(await _json(request, default=None)),
                                status_code=202)
        except SetupRefused as exc:
            return _error(exc.status, str(exc), exc.code)

    @app.delete("/setup/job")
    async def cancel_setup(request: Request) -> JSONResponse:
        """Cancel the running setup's download (an admin token); the config stays as it was."""
        refused = _forbidden(request)
        if refused is not None:
            return refused
        try:
            return JSONResponse(setup.cancel())
        except SetupRefused as exc:
            return _error(exc.status, str(exc), exc.code)

    @app.get("/settings")
    async def get_settings() -> JSONResponse:
        """The idle timeout in force, and the config file's value it defaults to."""
        return JSONResponse(gateway.settings.to_dict())

    @app.put("/settings")
    async def put_settings(request: Request) -> JSONResponse:
        """Set ``{"idle_timeout_minutes": N}``, 1 <= N <= 1440, fractions allowed.

        Takes effect on the reaper's next tick, no restart, and is kept in
        ``state/settings.json`` across one. Anything else in the body is a 400 naming the range.
        """
        try:
            body = await request.json()
        except ValueError:
            body = None
        try:
            gateway.settings.update(body)
        except ValueError as exc:
            return _error(400, str(exc), "bad_request")
        return JSONResponse(gateway.settings.to_dict())

    @app.post("/warm")
    async def warm(request: Request) -> JSONResponse:
        """Start models now and return at once (202); poll /status to see them become ready."""
        body = await _json(request)
        kinds = body.get("kinds") or (["text"] if body.get("images") is False else ["text", "image"])
        if not isinstance(kinds, list) or not all(isinstance(k, str) for k in kinds):
            return _error(400, '"kinds" must be a list such as ["text", "image"]', "bad_request")
        async with gateway.using() as manager:
            return JSONResponse({"warming": manager.warm(kinds), "models": manager.status()},
                                status_code=202)

    @app.post("/stop")
    async def stop() -> JSONResponse:
        """Hand every device back now, without waiting out the idle timer. The idle timeout
        itself is unchanged: the next request starts its model again."""
        async with gateway.using() as manager:
            await manager.stop_all("asked to stop")
        return JSONResponse({"stopped": True})

    @app.api_route("/v1/{path:path}", methods=["GET", "POST"])
    async def v1(path: str, request: Request) -> Response:
        """Everything OpenAI-shaped, routed on the path's segments.

        Empty segments are dropped: Omnia asks for ``<base>/models``, and a Base URL typed with
        a trailing slash makes that ``/v1//models``. Dot segments are refused, not resolved:
        forwarded, ``/v1/%2e%2e/metrics`` walks out of /v1 into the engine's own endpoints.
        """
        segments = [s for s in path.split("/") if s]
        if "." in segments or ".." in segments:
            return _error(400, "a path may not contain '.' or '..' segments", "invalid_request")
        # Nothing is served at /v1/ itself, and of images only generations: sent on, the text
        # model would answer those with a 404 of its own, after a cold start.
        if not segments:
            return _error(404, "nothing is served at /v1/ itself", "not_found")
        async with gateway.using() as manager:
            if segments[0] == "models":
                return _models(manager, "/".join(segments[1:]))
            if segments[0] == "images" and segments != ["images", "generations"]:
                return _error(404, f"/v1/{'/'.join(segments)} is not served here; images come "
                                   "from /v1/images/generations", "not_found")
            if segments[0] == "audio" and segments != ["audio", "transcriptions"]:
                return _error(404, f"/v1/{'/'.join(segments)} is not served here; speech is "
                                   "recognised at /v1/audio/transcriptions", "not_found")
            kind = _KINDS.get(segments[0], "text")
            body = await read_capped(request)
            if body is None:
                return _error(413, f"the request is over {MAX_BODY_BYTES // (1024 * 1024)} MB",
                              "too_large")
            content_type = request.headers.get("content-type", "")
            if MultipartForm.is_multipart(content_type):
                # A form may be a 120 MB recording: read off the event loop.
                model = await asyncio.to_thread(_model_of, body, content_type)
            else:
                model = _model_of(body, content_type)
            engine = manager.route(kind, model)
            if engine is None:
                return _error(501, f"no {kind} model is set up on this server yet; an admin can "
                                   "choose one (PUT /setup, or omnia-infer init)",
                              "not_configured")
            return await _forward(manager, engine, request, body, "/v1/" + "/".join(segments))

    return app


def _installer(home: ManagedHome) -> Installer:
    """The installer the setup API fetches with, for this machine."""
    builds = LlamaCppBuilds()
    return Installer(home, fetch=PinnedFetch(), host=builds.host(), builds=builds,
                     catalog=ModelCatalog())


def _models(manager: ModelManager, wanted: str) -> JSONResponse:
    """``/v1/models`` and ``/v1/models/<id>``, answered from config WITHOUT starting anything:
    clients call them to check a connection, and a cold start for that would burn a minute
    and a GPU."""
    listing = manager.listing()
    if not wanted:
        return JSONResponse({"object": "list", "data": listing})
    for entry in listing:
        if entry["id"] == wanted:
            return JSONResponse(entry)
    return _error(404, f"no model called {wanted!r} on this gateway", "not_found")


async def _json(request: Request, default: Any = _EMPTY) -> Any:
    """The body as a JSON object; ``{}`` (or ``default``) when it is empty, not JSON, or not
    an object."""
    try:
        data = await request.json()
    except Exception:  # noqa: BLE001 - an empty or non-JSON body means "the defaults"
        return {} if default is _EMPTY else default
    if isinstance(data, dict):
        return data
    return {} if default is _EMPTY else default


def _model_of(body: bytes, content_type: str = "") -> str:
    """The ``model`` a request names: a JSON body's, or a multipart form's (a transcription)."""
    if MultipartForm.is_multipart(content_type):
        try:
            return MultipartForm.parse(content_type, body, fields_only=True).get("model")
        except FormError:
            return ""
    try:
        data = json.loads(body) if body else {}
    except ValueError:
        return ""
    return str(data.get("model") or "") if isinstance(data, dict) else ""



def _described(exc: Exception) -> str:
    """The exception's message, or its type where it has none (httpx's timeouts have none)."""
    return str(exc) or type(exc).__name__


async def _forward(manager: ModelManager, engine: Engine, request: Request, body: bytes,
                   path: str) -> Response:
    headers = {k: v for k, v in request.headers.items() if k.lower() not in _SKIP_HEADERS}
    # Our token is ours; the engine is not asked to verify it and must not see it.
    headers.pop("authorization", None)
    headers.pop("x-api-key", None)
    try:
        upstream = await manager.forward(engine, request.method, path, body, headers)
    except EngineBusy as exc:
        # 503 + Retry-After: the honest answer is "come back", not "something broke".
        return _error(503, str(exc), "gpu_unavailable", {"Retry-After": "120"})
    except httpx.HTTPError as exc:
        # It started, then did not answer, or not in time: not the same thing to go and fix.
        return _error(502, f"the local engine did not answer: {_described(exc)}", "engine_error")
    except Exception as exc:  # noqa: BLE001 - one clear message, never a traceback
        return _error(502, f"local engine failed to start: {_described(exc)}", "engine_error")
    passthrough = {k: v for k, v in upstream.headers.items() if k.lower() not in _SKIP_HEADERS}
    if "text/event-stream" in upstream.headers.get("content-type", ""):
        return StreamingResponse(_relay(engine, upstream), status_code=upstream.status_code,
                                 headers=passthrough,
                                 media_type=upstream.headers.get("content-type"))
    return Response(content=upstream.content, status_code=upstream.status_code,
                    headers=passthrough)


async def _relay(engine: Engine, upstream: httpx.Response) -> AsyncIterator[bytes]:
    """A streamed reply, chunk by chunk as the engine sends it. The engine's response is closed
    when the stream ends, fails, or the client goes away (Starlette then cancels this), and
    the model's idle clock restarts from that moment."""
    try:
        async for chunk in upstream.aiter_raw():
            yield chunk
    except httpx.HTTPError:
        return  # the engine went away mid-stream: the client sees the stream end
    finally:
        await upstream.aclose()
        engine.touch()
