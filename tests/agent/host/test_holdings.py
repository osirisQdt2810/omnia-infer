"""``Holdings``: the engines prepared here (an operator's binary aside) with their modes, and the
models whose weights are present in this machine's weights folder."""

from __future__ import annotations

from omnia_infer.agent.host.holdings import Holdings
from omnia_infer.core.contracts.agent.protocol import Installed, InstalledEngine
from omnia_infer.library.install.state import InstallRecord, ModelLibrary


def _holdings(tmp_path):
    models = tmp_path / "models"
    record = InstallRecord(tmp_path / "state" / "installed.json")
    library = ModelLibrary(tmp_path / "state" / "library.json")
    return Holdings(record, library, models), record, library, models


def test_nothing_installed_holds_nothing(tmp_path):
    assert _holdings(tmp_path)[0].read() == Installed()


def test_prepared_engines_with_their_modes_and_no_operator_binary(tmp_path):
    holdings, record, _library, _models = _holdings(tmp_path)
    record.mark_installed("vllm", "gpu", "abc", "0.14.0")
    record.mark_installed("llamacpp", "gpu", "def", "0.14.0")
    record.mark_installed("llamacpp", "cpu", "def", "0.14.0")
    record.adopt("sglang", ("gpu",), "0.14.0")
    assert holdings.read().engines == (InstalledEngine("llamacpp", ("cpu", "gpu")),
                                       InstalledEngine("vllm", ("gpu",)))


def test_models_whose_weights_are_here(tmp_path):
    holdings, _record, library, models = _holdings(tmp_path)
    for model_id in ("here", "empty", "not-present"):
        (models / "text" / model_id).mkdir(parents=True)
    (models / "text" / "here" / "w.gguf").write_bytes(b"x")
    library.mark_weights("here", present=True, weights_dir=models / "text" / "here")
    library.mark_weights("empty", present=True, weights_dir=models / "text" / "empty")
    library.mark_weights("gone", present=True, weights_dir=models / "text" / "gone")
    library.mark_weights("not-present", present=False)
    read = holdings.read()
    assert read.models == ("here",)
    assert read.holds_model("here") and not read.holds_model("gone")


def test_weights_moved_intact_into_this_folder_count_and_elsewhere_do_not(tmp_path):
    holdings, _record, library, models = _holdings(tmp_path)
    old = tmp_path / "old-weights"
    for model_id in ("moved", "left"):
        (old / "text" / model_id).mkdir(parents=True)
        (old / "text" / model_id / "w.gguf").write_bytes(b"x")
        library.mark_weights(model_id, present=True, weights_dir=old / "text" / model_id)
    (models / "text" / "moved").mkdir(parents=True)
    (models / "text" / "moved" / "w.gguf").write_bytes(b"x")
    (models / "text" / "left").mkdir(parents=True)
    (models / "text" / "left" / "w.gguf.part").write_bytes(b"x")  # a fetch cancelled there
    assert holdings.read().models == ("moved",)


def test_a_folder_under_this_one_but_not_where_a_launch_reads_is_not_held(tmp_path):
    holdings, _record, library, models = _holdings(tmp_path)
    nested = models / "models" / "text" / "m"  # fetched under a deeper --models-dir before
    nested.mkdir(parents=True)
    (nested / "w.gguf").write_bytes(b"x")
    library.mark_weights("m", present=True, weights_dir=nested)
    assert holdings.read().models == ()
