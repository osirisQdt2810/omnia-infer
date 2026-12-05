"""The gateway: an OpenAI-compatible HTTP front for the configured models.

:class:`GatewayApp` is where the parts are put together: the gateway and its setup API, the
tokens and the lockout behind ONE middleware (:class:`~omnia_infer.server.access.AccessGuard`)
that runs before any route, so no route can forget it, and one router per area
(:mod:`omnia_infer.server.routes`). What a client may rely on:
https://github.com/osirisQdt2810/omnia/blob/main/docs/guidance/local-server/server-contract.md
"""

from __future__ import annotations

import contextlib
import dataclasses
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI

from omnia_infer import __version__
from omnia_infer.config import AppConfig
from omnia_infer.devices import DeviceProbe
from omnia_infer.managed import Capabilities, Installer, ManagedHome, ModelCatalog
from omnia_infer.server.access import AccessGuard, LegacyKey, Lockout, TokenStore
from omnia_infer.server.routes import (
    CapabilitiesRoutes,
    ControlRoutes,
    OpenAIRoutes,
    SetupRoutes,
    StatusRoutes,
)
from omnia_infer.server.serving import Gateway
from omnia_infer.server.setup import SetupService


class GatewayApp:
    """Builds the FastAPI app for one config: its collaborators, the guard, and the routes."""

    def __init__(self, config: AppConfig, probe: Optional[DeviceProbe] = None) -> None:
        home = ManagedHome(config.home)
        # A home 0.3's init set up has no [managed] table yet: it is managed all the same, and
        # the setup API writes one the first time it changes it.
        legacy = home.legacy_selection(config, frozenset(
            pin.id for pin in ModelCatalog().of_kind("text")))
        if legacy is not None:
            config = dataclasses.replace(config, managed=legacy)
        self.home = home
        self.gateway = Gateway(config, probe)
        self.setup = SetupService(self.gateway, home,
                                  capabilities=lambda: Capabilities.here(home),
                                  installer=lambda: Installer.here(home))
        self.tokens = TokenStore(config.paths.tokens_file)
        key = LegacyKey(config.paths.legacy_key_file).read()
        if key:
            with contextlib.suppress(ValueError):  # held under another name: that one stands
                self.tokens.adopt(LegacyKey.TOKEN_NAME, key)
        self.lockout = Lockout()

    def build(self) -> FastAPI:
        # No schema and no docs pages: no client needs them, and they would be one more route to
        # keep behind the token.
        app = FastAPI(title="omnia-infer", version=__version__, lifespan=self._lifespan,
                      docs_url=None, redoc_url=None, openapi_url=None)
        app.state.gateway, app.state.setup = self.gateway, self.setup
        app.state.tokens, app.state.lockout = self.tokens, self.lockout
        app.middleware("http")(AccessGuard(self.tokens, self.lockout))
        for routes in (StatusRoutes(self.gateway), CapabilitiesRoutes(self.gateway, self.home),
                       SetupRoutes(self.setup), ControlRoutes(self.gateway),
                       OpenAIRoutes(self.gateway)):
            app.include_router(routes.router())
        return app

    @asynccontextmanager
    async def _lifespan(self, _app: FastAPI):
        self.gateway.start()
        try:
            yield
        finally:
            # A setup job first: left running, it would swap in and start models after the
            # gateway had stopped them. Then never leave a device held by a gateway going away.
            await self.setup.shutdown()
            await self.gateway.shutdown()


def create_app(config: AppConfig, probe: Optional[DeviceProbe] = None) -> FastAPI:
    """The gateway's app for ``config`` (see :class:`GatewayApp`)."""
    return GatewayApp(config, probe).build()
