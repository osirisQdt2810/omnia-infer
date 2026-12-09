from __future__ import annotations

from omnia_infer.client import AdminClient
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


def test_fetch_model_posts_the_mode_and_returns_a_fetch_job():
    transport = FakeTransport([(202, {"id": "j1", "kind": "fetch", "target": "qwen3-4b",
                                      "state": "queued"})])
    client = AdminClient("http://127.0.0.1:8721", "omnia-admin", transport=transport)
    job = client.fetch_model("qwen3-4b", "gpu")
    assert job.kind == "fetch" and job.target == "qwen3-4b"
    call = transport.calls[0]
    assert call["method"] == "POST" and call["url"].endswith("/admin/models/qwen3-4b/fetch")
    assert call["body"] == b'{"mode": "gpu"}'


def test_a_remove_job_says_what_it_freed():
    transport = FakeTransport([(202, {"id": "j2", "kind": "remove", "target": "qwen3-4b",
                                      "state": "done", "freed_mib": 2497})])
    client = AdminClient("http://127.0.0.1:8721", "omnia-admin", transport=transport)
    job = client.remove_model("qwen3-4b", part="weights")
    assert job.freed_mib == 2497
    assert transport.calls[0]["url"].endswith("/admin/models/qwen3-4b?part=weights")


def test_a_listing_says_whether_the_token_may_manage_and_what_each_mode_has():
    transport = FakeTransport([(200, _listing({
        "installed_mib": 466,
        "modes": {"cpu": {"availability": "available", "supported": True, "installed": True,
                          "loaded": True, "device": "cpu:0"}}}) | {"can_manage": False})])
    listing = AdminClient("http://127.0.0.1:8721", transport=transport).models()
    model = listing.models[0]
    assert listing.can_manage is False and model.installed_mib == 466
    cpu = model.modes["cpu"]
    assert (cpu.supported, cpu.installed, cpu.loaded, cpu.device) == (True, True, True, "cpu:0")


def _status(worker: dict) -> dict:
    return {"version": "0.10.0", "workers": [{"model": "q", "kind": "text", "running": True,
                                              **worker}]}


def test_a_status_from_a_server_older_than_0_10_has_no_replicas():
    transport = FakeTransport([(200, _status({}))])
    [worker] = AdminClient("http://127.0.0.1:8721", transport=transport).status().workers
    assert worker.replicas == ()


def test_a_status_lists_each_replica_launch():
    from omnia_infer.client.schemas.admin.status import ReplicaStatus

    replica = {"device": "nvidia:1", "port": 41001, "running": True, "starting": False,
               "in_flight": 3, "argv": ["serve", "--max-num-seqs", "8"], "later": "ignored"}
    transport = FakeTransport([(200, _status({"replicas": [replica]}))])
    [worker] = AdminClient("http://127.0.0.1:8721", transport=transport).status().workers
    assert worker.replicas == (ReplicaStatus("nvidia:1", 41001, True, False, 3,
                                             ("serve", "--max-num-seqs", "8")),)
