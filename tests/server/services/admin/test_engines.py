"""``EngineService.remove_env()``: an engine's mode leaves the record (every model on it is
not prepared there from now on); its env folder, shared by its modes, goes once no mode is
left — unless a pool is live on it in ``ModelManager`` right now: a hand-config model (§2.9)
is served without the record, so the record alone would miss it."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.inference.install.engine import EngineUninstaller
from omnia_infer.inference.install.state.engines import InstallRecord
from omnia_infer.inference.serving.model_manager import ModelManager
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.server.services.admin.engines import EngineService


def _service(tmp_path, model_manager, modes=("cpu",)):
    install_record = InstallRecord(tmp_path / "installed.json")
    for mode in modes:
        install_record.mark_installed("piper", mode, "deadbeef", "0.6.0")
    engines_root = tmp_path / "engines"
    (engines_root / "piper" / "env").mkdir(parents=True)
    (engines_root / "piper" / "env" / "marker").write_text("x")
    return EngineService(install_record, EngineUninstaller(), engines_root,
                         model_manager), install_record, engines_root


def _pool() -> WorkerPool:
    return WorkerPool("m", 0, None, launch_factory=lambda port, device, offload: None)


def test_remove_env_never_deletes_an_env_a_live_hand_config_pool_still_uses(tmp_path):
    model_manager = ModelManager({})
    model_manager.register(ModelRef("hand-model", Mode.CPU), "text", _pool(), "cpu", "piper")
    service, install_record, engines_root = _service(tmp_path, model_manager)

    assert service.remove_env("piper", "cpu") is False

    assert (engines_root / "piper" / "env" / "marker").is_file()
    assert "piper" not in install_record.read()


def test_remove_env_deletes_the_env_once_no_mode_and_no_live_pool_needs_it(tmp_path):
    service, install_record, engines_root = _service(tmp_path, ModelManager({}))

    assert service.remove_env("piper", "cpu") is True

    assert not (engines_root / "piper").exists()
    assert "piper" not in install_record.read()


def test_remove_env_keeps_the_folder_another_mode_still_uses(tmp_path):
    service, install_record, engines_root = _service(tmp_path, ModelManager({}),
                                                     modes=("cpu", "gpu"))

    assert service.remove_env("piper", "gpu") is False

    assert (engines_root / "piper" / "env" / "marker").is_file()
    assert install_record.read()["piper"].modes == ("cpu",)
