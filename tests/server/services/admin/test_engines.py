"""``EngineService.prune()``: an engine env is "in use" either because the prepared library
still references it, or because a pool is live in ``ModelManager`` right now — a hand-config
model (§2.9) is served without ever touching the library, so the library alone would miss it."""

from __future__ import annotations

from omnia_infer.inference.install.engine import EngineUninstaller
from omnia_infer.inference.install.state.engines import InstallRecord
from omnia_infer.inference.install.state.models import ModelLibrary
from omnia_infer.inference.serving import ModelManager
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.server.services.admin.engines import EngineService


def _service(tmp_path, model_manager):
    install_record = InstallRecord(tmp_path / "installed.json")
    install_record.mark_installed("piper", "cpu", "deadbeef", "0.6.0")
    engines_root = tmp_path / "engines"
    (engines_root / "piper" / "env").mkdir(parents=True)
    (engines_root / "piper" / "env" / "marker").write_text("x")
    model_library = ModelLibrary(tmp_path / "library.json")
    return EngineService(install_record, model_library, EngineUninstaller(), engines_root,
                         model_manager), install_record, engines_root


def _pool() -> WorkerPool:
    return WorkerPool("m", 0, None, launch_factory=lambda port, device: None)


def test_prune_never_deletes_an_env_a_live_hand_config_pool_still_uses(tmp_path):
    """A hand-config model never touches ``ModelLibrary``, so the library's own "in use"
    bookkeeping alone would wrongly call this engine unused."""
    model_manager = ModelManager({})
    model_manager.register("hand-model", "text", _pool(), "cpu", False, "piper")
    service, install_record, engines_root = _service(tmp_path, model_manager)

    removed = service.prune()

    assert removed == []
    assert (engines_root / "piper" / "env" / "marker").is_file()
    assert "piper" in install_record.read()


def test_prune_still_removes_an_engine_nothing_live_or_prepared_needs(tmp_path):
    """The fix must not make prune() a no-op: an engine neither the library nor a live pool
    needs any more is still removed."""
    model_manager = ModelManager({})
    service, install_record, engines_root = _service(tmp_path, model_manager)

    removed = service.prune()

    assert removed == ["piper"]
    assert not (engines_root / "piper").exists()
    assert "piper" not in install_record.read()
