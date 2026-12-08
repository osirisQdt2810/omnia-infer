"""``Container.restore_selection()``: the real bug this is for — ``/v1/models`` answering
``[]`` and chat answering 501 after a restart, because nothing re-registered the saved
``[selection]`` (or a hand config's own ``[[models]]``) into a fresh ``ModelManager``."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from omnia_infer.inference.catalog.models import PinnedAsset
from omnia_infer.server.api import ApiApp
from omnia_infer.server.bootstrap.container import Container


def _prepare_and_select(home_root: Path, model_id: str, mode: str) -> None:
    """Exactly what a real ``PUT /admin/selection`` leaves on disk, without running one — the
    SAME files a restart reads back."""
    container = Container(home_root)
    container.model_library.mark_weights(model_id, present=True, weights_mib=1,
                                         weights_dir=container.home.model_dir("text", model_id))
    container.selection_store.write({"text": {"model": model_id, "mode": mode}})


def test_a_restarted_gateway_serves_the_same_selection_again(tmp_path):
    _prepare_and_select(tmp_path, "qwen3-1.7b-q4_k_m", "cpu")

    restarted = Container(tmp_path)  # a brand new process, same home: a real restart
    assert restarted.model_manager.model_ids_of("text") == []  # nothing registered yet

    restarted.restore_selection()

    assert restarted.model_manager.route("text", "") == "qwen3-1.7b-q4_k_m"


def test_an_unchosen_home_restores_nothing_and_does_not_fail(tmp_path):
    Container(tmp_path).restore_selection()  # no [selection] at all: a no-op, not an error


def test_a_selected_model_this_catalog_no_longer_knows_is_skipped_not_fatal(tmp_path):
    """A saved [selection] naming a model id a newer/older catalog dropped must not crash
    startup — restore_selection() runs as an on_startup hook, so an uncaught KeyError here
    would take the whole gateway down."""
    _prepare_and_select(tmp_path, "qwen3-1.7b-q4_k_m", "cpu")
    container = Container(tmp_path)
    container.selection_store.write({"text": {"model": "no-such-model", "mode": "cpu"}})

    container.restore_selection()  # must not raise

    assert container.model_manager.model_ids_of("text") == []


def test_v1_models_lists_it_again_after_a_real_restart(tmp_path):
    """The exact review complaint, through the real HTTP stack: /v1/models answered [] after
    a restart, because nothing ran this on startup. ApiApp's own on_startup hook is what a real
    `omnia-infer serve` runs — TestClient's context manager fires it the same way uvicorn
    would."""
    _prepare_and_select(tmp_path, "qwen3-1.7b-q4_k_m", "cpu")

    restarted = Container(tmp_path)
    app = ApiApp(restarted).build()
    with TestClient(app) as client:
        token = restarted.tokens.issue("t")
        response = client.get("/v1/models", headers={"Authorization": f"Bearer {token}"})

    assert response.status_code == 200
    ids = [m["id"] for m in response.json()["data"]]
    assert ids == ["qwen3-1.7b-q4_k_m"]


def test_v1_models_reports_gpu_mode_and_on_gpu_for_a_restored_hand_config_model(tmp_path):
    """The review's own bug: a model restored (or picked) in GPU mode answered ``"mode": ""``
    and ``"on_gpu": false`` on ``/v1/models`` (``ModelManager.listing()`` dropped both) — a
    hand ``[[models]]`` entry naming no ``probe`` is GPU by default (§2.9), the same real path
    a restart re-registers it through."""
    (tmp_path / "config.toml").write_text("""
[[models]]
id = "gemma"
kind = "text"
engine = "vllm"

[models.options]
model = "google/gemma-3-4b-it"
""", encoding="utf-8")

    container = Container(tmp_path)
    app = ApiApp(container).build()
    with TestClient(app) as client:
        token = container.tokens.issue("t")
        response = client.get("/v1/models", headers={"Authorization": f"Bearer {token}"})

    entry = next(m for m in response.json()["data"] if m["id"] == "gemma")
    assert entry["mode"] == "gpu"
    assert entry["on_gpu"] is True


def test_a_hand_config_model_registers_on_its_own_engine_and_port(tmp_path):
    (tmp_path / "config.toml").write_text("""
[[models]]
id = "my-vllm-model"
kind = "text"
engine = "vllm"
port = 9100

[models.options]
model = "Qwen/Qwen2.5-14B-Instruct-AWQ"
""", encoding="utf-8")

    container = Container(tmp_path)
    container.restore_selection()

    assert container.model_manager.route("text", "") == "my-vllm-model"


def test_a_hand_config_model_with_no_port_at_all_still_registers(tmp_path):
    """The review's own named bug: a hand entry naming no port used to be refused by the
    reader as "missing 'port'" and silently skipped here — 0.6 never reads it back (WorkerPool
    always picks its own free one), so there is nothing to require."""
    (tmp_path / "config.toml").write_text("""
[[models]]
id = "my-vllm-model"
kind = "text"
engine = "vllm"

[models.options]
model = "Qwen/Qwen2.5-14B-Instruct-AWQ"
""", encoding="utf-8")

    container = Container(tmp_path)
    container.restore_selection()

    assert container.model_manager.route("text", "") == "my-vllm-model"


def test_a_hand_config_model_whose_engine_has_an_install_record_uses_its_dedicated_env(
        tmp_path):
    """§2.9: an install record entry always means the dedicated env, whatever it says; only a
    hand model with no record and no dedicated venv falls back to the gateway's interpreter."""
    (tmp_path / "config.toml").write_text("""
[[models]]
id = "my-vllm-model"
kind = "text"
engine = "vllm"

[models.options]
model = "Qwen/Qwen2.5-14B-Instruct-AWQ"
""", encoding="utf-8")

    container = Container(tmp_path)
    container.install_record.mark_installed("vllm", "gpu", "sha", container.version)

    container.restore_selection()

    from omnia_infer.devices.probe import Device
    from omnia_infer.inference.engines.launch import EngineEnv

    (pool, _on_gpu), = container.model_manager.pools()
    device = Device(backend="nvidia", index=0, name="nvidia", memory_total_mib=24000)
    launch = pool._launch_factory(9999, device)
    env = EngineEnv(container.home.engine_dir("vllm") / "env", container.home.model_cache)
    assert launch.argv[0] == str(env.python)


def test_a_hand_config_model_naming_an_unknown_engine_is_skipped_not_fatal(tmp_path, caplog):
    (tmp_path / "config.toml").write_text("""
[[models]]
id = "ghost"
kind = "text"
engine = "no-such-engine"
port = 9101
""", encoding="utf-8")

    container = Container(tmp_path)
    container.restore_selection()  # must not raise

    assert container.model_manager.model_ids_of("text") == []


def test_a_selection_sharing_a_hand_configs_id_wins_with_a_logged_warning(tmp_path, caplog):
    """The review's own named NIT: a hand [[models]] entry and the catalog's own [selection]
    must never silently clobber each other when they share an id — the selection wins (it
    registers second), but an operator must be told, not left to notice a vLLM model quietly
    answering as something else."""
    (tmp_path / "config.toml").write_text("""
[[models]]
id = "qwen3-1.7b-q4_k_m"
kind = "text"
engine = "vllm"

[models.options]
model = "some/other-repo"
""", encoding="utf-8")
    _prepare_and_select(tmp_path, "qwen3-1.7b-q4_k_m", "cpu")
    container = Container(tmp_path)

    import logging

    with caplog.at_level(logging.WARNING):
        container.restore_selection()

    assert container.model_manager.engines_in_use() == {"llamacpp"}  # the selection's own
    assert any("qwen3-1.7b-q4_k_m" in r.getMessage() and "selection wins" in r.getMessage()
              for r in caplog.records)


def test_a_selected_model_whose_engine_cannot_run_here_is_skipped_not_fatal(tmp_path, monkeypatch):
    _prepare_and_select(tmp_path, "qwen3-1.7b-q4_k_m", "cpu")
    container = Container(tmp_path)
    monkeypatch.setattr(container.model_offer, "try_resolve", lambda *a, **k: None)

    container.restore_selection()  # must not raise

    assert container.model_manager.model_ids_of("text") == []


async def test_weights_moved_with_the_models_dir_are_served_after_a_restart(tmp_path,
                                                                           monkeypatch):
    """The record names the folder they were fetched into; the files now sit under a new
    ``--models-dir``. Restore refreshes the record from disk, so a request is forwarded rather
    than refused ``ModelNotReady`` (missing weights) forever."""
    import dataclasses

    from omnia_infer.server.services.inference import UpstreamCall

    model_id = "qwen3-1.7b-q4_k_m"
    old_dir = tmp_path / "old" / "text" / model_id
    container = Container(tmp_path)
    container.model_library.mark_weights(model_id, present=True, weights_mib=1,
                                         weights_dir=old_dir)
    container.selection_store.write({"text": {"model": model_id, "mode": "cpu"}})

    restarted = Container(tmp_path, models_dir=tmp_path / "new")
    real_resolve = restarted.model_offer.try_resolve
    asset = PinnedAsset("http://example/m.gguf", 10, "0" * 64)
    monkeypatch.setattr(restarted.model_offer, "try_resolve", lambda *a, **k: dataclasses.replace(
        real_resolve(*a, **k), assets=(asset,)))  # a small pinned file, not a 1 GB one
    new_dir = restarted.home.model_dir("text", model_id)
    new_dir.mkdir(parents=True)
    (new_dir / "m.gguf").write_bytes(b"0" * 10)

    async def forward(*args, **kwargs):
        return "forwarded", None

    monkeypatch.setattr(restarted.model_manager, "forward", forward)

    restarted.restore_selection()
    reply = await restarted.inference_service.call(
        "text", UpstreamCall("POST", "/v1/chat/completions", b"{}"))

    assert reply == ("forwarded", None)
    assert restarted.model_library.entry(model_id).weights_dir == str(new_dir)
