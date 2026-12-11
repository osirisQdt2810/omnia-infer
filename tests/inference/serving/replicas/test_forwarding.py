"""``ForwardedRequest``: what of a client's request an engine sees, wherever it is sent from."""

from __future__ import annotations

import json

from omnia_infer.inference.serving.replicas.forwarding import ForwardedRequest


def test_hop_by_hop_headers_credentials_and_the_mode_header_never_reach_an_engine():
    kept = ForwardedRequest.headers({"Content-Type": "application/json", "Host": "gw",
                                     "Content-Length": "9", "Authorization": "Bearer t",
                                     "X-Api-Key": "t", "Cookie": "c", "X-Omnia-Mode": "gpu",
                                     "Connection": "keep-alive", "X-Request-Id": "r1"})
    assert kept == [("Content-Type", "application/json"), ("X-Request-Id", "r1")]


def test_a_json_object_gets_the_replicas_model_and_anything_else_goes_as_it_came():
    assert json.loads(ForwardedRequest.body(b'{"model": "alias", "n": 1}', "real")) == {
        "model": "real", "n": 1}
    for body in (b"[1, 2]", b"not json {", b"", b'  {"broken": '):
        assert ForwardedRequest.body(body, "real") == body
    assert ForwardedRequest.body(b'{"model": "x"}', "") == b'{"model": "x"}'
