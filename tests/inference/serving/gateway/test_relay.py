"""``SupervisorRelay``: what a gateway worker does not serve reaches the supervisor's own app as
the client sent it (its ``X-Forwarded-For`` kept, or added), and comes back as the supervisor
answered it, chunk by chunk; hop-by-hop headers never cross."""

from __future__ import annotations

import json

import httpx

from omnia_infer.inference.serving.gateway.relay import SupervisorRelay


async def _streamed(*parts: bytes):
    """A body as a real connection streams it (a mock's bytes count as read already)."""
    for part in parts:
        yield part


class Admin:
    """The supervisor's app, as the relay's transport reaches it."""

    def __init__(self, response: httpx.Response | Exception) -> None:
        self.response = response
        self.seen: list[httpx.Request] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        self.seen.append(request)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _client(admin: Admin) -> httpx.AsyncClient:
    relay = SupervisorRelay("http://127.0.0.1:9100/",
                            transport=httpx.MockTransport(admin))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=relay, client=("203.0.113.7", 5)),
                             base_url="http://gateway")


async def test_the_request_reaches_the_supervisor_as_the_client_sent_it():
    admin = Admin(httpx.Response(200, content=_streamed(b'{"ok": true}'),
                                 headers={"content-type": "application/json"}))
    async with _client(admin) as client:
        response = await client.post("/admin/models/m/fetch?force=1", content=b'{"a": 1}',
                                     headers={"Authorization": "Bearer t",
                                              "Connection": "keep-alive", "TE": "trailers"})
    [request] = admin.seen
    assert str(request.url) == "http://127.0.0.1:9100/admin/models/m/fetch?force=1"
    assert request.method == "POST" and request.content == b'{"a": 1}'
    assert request.headers["authorization"] == "Bearer t"
    assert request.headers["x-forwarded-for"] == "203.0.113.7"
    assert "te" not in request.headers  # the client's hop-by-hop headers stay with it
    assert response.status_code == 200 and response.json() == {"ok": True}


async def test_a_clients_own_forwarded_for_is_kept_untouched():
    admin = Admin(httpx.Response(204, content=_streamed()))
    async with _client(admin) as client:
        await client.get("/v1/models", headers={"X-Forwarded-For": "198.51.100.2, 10.0.0.1"})
    [request] = admin.seen
    assert request.headers.get_list("x-forwarded-for") == ["198.51.100.2, 10.0.0.1"]


async def test_the_answer_comes_back_chunk_by_chunk_without_hop_by_hop_headers():
    admin = Admin(httpx.Response(200, content=_streamed(b"part one, ", b"part two"), headers={
        "content-type": "text/plain", "x-request-id": "r9", "date": "Thu", "server": "uvicorn",
        "keep-alive": "timeout=5"}))
    async with _client(admin) as client:
        response = await client.get("/metrics")
    assert response.text == "part one, part two"
    assert response.headers["x-request-id"] == "r9"
    assert "date" not in response.headers and "server" not in response.headers
    assert "keep-alive" not in response.headers


async def test_a_supervisor_that_does_not_answer_is_a_502():
    async with _client(Admin(httpx.ConnectError("refused"))) as client:
        response = await client.get("/admin/status")
    assert response.status_code == 502
    error = json.loads(response.content)["error"]
    assert error["code"] == "internal_error" and "supervisor" in error["message"]
