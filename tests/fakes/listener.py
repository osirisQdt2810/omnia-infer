"""``Listener``: the standard library's HTTP server without its question to the DNS for this
machine's name at every start. The suite starts hundreds, and CI's Macs wait seconds for each."""

from __future__ import annotations

from http.server import ThreadingHTTPServer
from socketserver import TCPServer


class Listener(ThreadingHTTPServer):
    def server_bind(self) -> None:
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]
