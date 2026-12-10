"""``SideListener``: an app on a socket of its own inside a running loop, over TLS a client
checks against the CA, then stopped; plain on loopback; a port in use is an ``OSError``; and the
process's signal handlers are the same before, during and after."""

from __future__ import annotations

import signal
import socket
import ssl

import httpx
import pytest
import trustme

from omnia_infer.server.bootstrap.listener import SideListener


async def app(scope, receive, send):
    if scope["type"] != "http":
        return
    await send({"type": "http.response.start", "status": 200,
                "headers": [(b"content-type", b"text/plain")]})
    await send({"type": "http.response.body", "body": b"side"})


def _handlers():
    names = [n for n in ("SIGTERM", "SIGINT", "SIGHUP") if hasattr(signal, n)]
    return {name: signal.getsignal(getattr(signal, name)) for name in names}


async def test_it_serves_over_tls_and_stops(tmp_path):
    ca = trustme.CA()
    cert = ca.issue_cert("127.0.0.1", "localhost")
    cert.private_key_and_cert_chain_pem.write_to_path(str(tmp_path / "server.pem"))
    ca.cert_pem.write_to_path(str(tmp_path / "ca.pem"))
    before = _handlers()
    listener = SideListener(app, host="127.0.0.1", port=0, certfile=str(tmp_path / "server.pem"),
                            keyfile=str(tmp_path / "server.pem"))
    port = await listener.start()
    assert listener.tls and port and _handlers() == before
    trusted = ssl.create_default_context(cafile=str(tmp_path / "ca.pem"))
    async with httpx.AsyncClient(verify=trusted) as client:
        response = await client.get(f"https://127.0.0.1:{port}/")
    async with httpx.AsyncClient(verify=True) as client:
        with pytest.raises(httpx.ConnectError):
            await client.get(f"https://127.0.0.1:{port}/")
    await listener.stop()
    assert response.text == "side" and _handlers() == before
    async with httpx.AsyncClient(verify=trusted) as client:
        with pytest.raises(httpx.ConnectError):
            await client.get(f"https://127.0.0.1:{port}/")


async def test_plain_on_loopback_and_a_taken_port_is_an_os_error():
    listener = SideListener(app, host="127.0.0.1", port=0)
    port = await listener.start()
    async with httpx.AsyncClient() as client:
        assert (await client.get(f"http://127.0.0.1:{port}/")).text == "side"
    taken = SideListener(app, host="127.0.0.1", port=port)
    with pytest.raises(OSError):
        await taken.start()
    await listener.stop()
    await taken.stop()


def test_ipv6_is_bound_as_such():
    if not socket.has_ipv6:
        pytest.skip("no IPv6 here")
    listener = SideListener(app, host="::1", port=0)
    try:
        sock = listener._bind()
    except OSError:
        pytest.skip("no IPv6 loopback here")
    assert sock.family == socket.AF_INET6
    sock.close()
