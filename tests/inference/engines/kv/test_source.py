"""``EngineKvEvents``: where an engine publishes its KV events."""

from __future__ import annotations

from omnia_infer.inference.engines.kv.source import EngineKvEvents


def test_the_endpoint_gives_its_host_and_port():
    source = EngineKvEvents("tcp://127.0.0.1:41874", "vllm")
    assert (source.host, source.port) == ("127.0.0.1", 41874)


def test_no_endpoint_or_another_transport_has_no_port():
    assert EngineKvEvents().port is None and EngineKvEvents().host == ""
    assert EngineKvEvents("ipc:///tmp/kv").port is None
    assert EngineKvEvents("tcp://127.0.0.1:notaport").port is None
