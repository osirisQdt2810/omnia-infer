"""A route that reaches a model says its own kind, path and permission: nothing it serves is missing
from what it says, and nobody else has to know it."""

from __future__ import annotations

import pytest
from starlette.routing import WebSocketRoute

from omnia_infer.client.schemas.values import Kind
from omnia_infer.gateway.api.app import ROUTERS, permissions


@pytest.mark.parametrize("router", ROUTERS)
def test_what_it_serves_is_what_it_says(router):
    served = set()
    for route in router(inference=None).router().routes:
        methods = {"WEBSOCKET"} if isinstance(route, WebSocketRoute) else route.methods
        served |= {(method, route.path) for method in methods}
    assert served == {(e.method, e.path) for e in router.endpoints}


def test_every_kind_of_model_is_reached_by_a_path_that_needs_an_infer_permission():
    endpoints = [endpoint for router in ROUTERS for endpoint in router.endpoints]
    assert {endpoint.kind for endpoint in endpoints} == {kind.value for kind in Kind}
    for endpoint in endpoints:
        assert endpoint.permission.value.startswith("infer.")
        assert permissions().scope_for(endpoint.method, endpoint.path) is endpoint.permission
