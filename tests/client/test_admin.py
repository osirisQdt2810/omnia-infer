from __future__ import annotations

from omnia_infer.client import AdminClient
from omnia_infer.client.schemas.admin.selection import ModelChoice, SelectionUpdate
from tests.client.helpers import FakeTransport


def test_machine_decodes_a_full_report():
    transport = FakeTransport([(200, {
        "os": "linux", "arch": "x86_64", "python": "3.12.1", "ram_mib": 196608,
        "cpu": {"cores": 48}, "glibc": "2.35",
        "gpus": [{"backend": "nvidia", "index": 0, "name": "A5000", "memory_total_mib": 24564}],
        "accelerators": {"cuda_driver": "12.4"},
        "mode_support": {"gpu": {"supported": True}},
    })])
    client = AdminClient("http://127.0.0.1:8721", "omnia-admin", transport=transport)
    report = client.machine()
    assert report.gpus[0].name == "A5000"
    assert report.mode_support["gpu"].supported is True


def test_models_builds_the_query_string_from_filters():
    transport = FakeTransport([(200, {"models": [], "disk": {"weights_mib": 0, "envs_mib": 0,
                                                             "free_mib": 0}})])
    client = AdminClient("http://127.0.0.1:8721", transport=transport)
    client.models(kind="text", mode="gpu", prepared=True)
    url = transport.calls[0]["url"]
    assert "kind=text" in url and "mode=gpu" in url and "prepared=true" in url


def _listing(model: dict) -> dict:
    return {"models": [{"id": "whisper-small.en", "kind": "stt", "name": "Whisper small.en",
                        "licence": "MIT", "size_mib": 486, "modes": {}, **model}],
            "disk": {"weights_mib": 0, "envs_mib": 0, "free_mib": 0}}


def test_models_decodes_a_models_family_and_size():
    transport = FakeTransport([(200, _listing({"family": "Whisper", "size_label": "small.en"}))])
    model = AdminClient("http://127.0.0.1:8721", transport=transport).models().models[0]
    assert (model.family, model.size_label) == ("Whisper", "small.en")


def test_a_server_older_than_0_7_3_has_no_family():
    transport = FakeTransport([(200, _listing({}))])
    model = AdminClient("http://127.0.0.1:8721", transport=transport).models().models[0]
    assert (model.family, model.size_label) == ("", "")


def test_prepare_model_returns_a_job():
    transport = FakeTransport([(202, {"id": "j1", "kind": "prepare", "target": "qwen3-4b",
                                      "state": "running", "percent": 0.0})])
    client = AdminClient("http://127.0.0.1:8721", "omnia-admin", transport=transport)
    job = client.prepare_model("qwen3-4b", ("gpu",))
    assert job.state == "running" and job.kind == "prepare"
    assert transport.calls[0]["method"] == "POST"
    assert transport.calls[0]["url"].endswith("/admin/models/qwen3-4b/prepare")


def test_update_selection_sends_a_put():
    transport = FakeTransport([(202, {"id": "j1", "kind": "selection", "target": "",
                                      "state": "running"})])
    client = AdminClient("http://127.0.0.1:8721", "omnia-admin", transport=transport)
    client.update_selection(SelectionUpdate(text=ModelChoice("qwen3-4b", "gpu")))
    assert transport.calls[0]["method"] == "PUT"
