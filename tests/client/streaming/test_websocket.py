"""``WebSocket``: the client side of RFC 6455 against a loopback server: the handshake (its
headers, a refusal read as the error body, a wrong accept), masked frames out, whole messages
in (a fragmented one joined, a ping answered), and the close."""

from __future__ import annotations

import json
import struct

import pytest

from omnia_infer.client import InferError
from omnia_infer.client.streaming.websocket import BINARY, CLOSE, PING, PONG, TEXT, WebSocket
from tests.client.streaming.socket_server import SocketServer


def test_the_handshake_carries_the_headers_and_frames_go_both_ways():
    seen = []

    def script(side):
        seen.append(side.read())
        seen.append(side.read())
        side.text("héllo")
        side.send(TEXT, b"par", fin=False)
        side.send(PING, b"are you there")
        side.send(0x0, b"ts")
        seen.append(side.read())  # the pong
        side.close()

    server = SocketServer(script)
    socket = WebSocket.connect(server.url + "/v1/audio/stream", {"Authorization": "Bearer k",
                                                                 "X-Omnia-Mode": "gpu"})
    socket.send_text("start")
    socket.send_binary(bytes(range(256)) * 600)

    assert socket.receive().text == "héllo"
    assert socket.receive().text == "parts"
    closing = socket.receive()
    server.join()

    assert closing.opcode == CLOSE and closing.code == 1000 and socket.closed
    assert "GET /v1/audio/stream HTTP/1.1" in server.side.request
    assert "Authorization: Bearer k" in server.side.request
    assert "X-Omnia-Mode: gpu" in server.side.request
    assert seen[0] == (TEXT, b"start")
    assert seen[1] == (BINARY, bytes(range(256)) * 600)
    assert seen[2] == (PONG, b"are you there")
    assert server.errors == []


def test_a_refused_handshake_raises_its_error_body():
    body = json.dumps({"error": {"message": "invalid or missing API key",
                                 "code": "unauthorized"}}).encode()
    server = SocketServer(lambda side: None, status=401, body=body)

    with pytest.raises(InferError) as caught:
        WebSocket.connect(server.url + "/v1/audio/stream", {})

    assert (caught.value.status, caught.value.code) == (401, "unauthorized")
    assert caught.value.message == "invalid or missing API key"


def test_an_old_server_s_404_says_it_has_no_live_transcription():
    server = SocketServer(lambda side: None, status=404, body=b'{"detail":"Not Found"}')

    with pytest.raises(InferError) as caught:
        WebSocket.connect(server.url + "/v1/audio/stream", {})

    assert caught.value.code == "not_found" and "1.5" in caught.value.message


def test_a_wrong_accept_is_not_a_websocket():
    server = SocketServer(lambda side: None, bad_accept=True)

    with pytest.raises(InferError, match="handshake does not match"):
        WebSocket.connect(server.url + "/x", {})


def test_the_connection_ending_reads_as_an_abnormal_close():
    server = SocketServer(lambda side: None)
    socket = WebSocket.connect(server.url + "/x", {})
    server.join()

    message = socket.receive()

    assert (message.opcode, message.code) == (CLOSE, 1006) and socket.closed


def test_close_sends_its_code_once_and_a_send_after_it_fails():
    codes = []
    server = SocketServer(lambda side: codes.append(side.read()))
    socket = WebSocket.connect(server.url + "/x", {})

    socket.close(1000)
    socket.close(1000)
    server.join()

    assert codes == [(CLOSE, struct.pack("!H", 1000))]
    with pytest.raises(OSError):
        socket.send_text("late")
