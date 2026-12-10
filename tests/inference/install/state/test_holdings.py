"""``Holdings``: the engines prepared here (an operator's binary aside) with their modes, and the
models whose weights are present in this machine's weights folder."""

from __future__ import annotations

from omnia_infer.inference.agents.protocol import Installed, InstalledEngine
from omnia_infer.inference.install.state import Holdings, InstallRecord, ModelLibrary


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
    for model_id in ("here", "gone", "elsewhere", "not-present"):
        (models / "text" / model_id).mkdir(parents=True)
    (tmp_path / "other" / "elsewhere").mkdir(parents=True)
    library.mark_weights("here", present=True, weights_dir=models / "text" / "here")
    library.mark_weights("gone", present=True, weights_dir=models / "text" / "missing")
    library.mark_weights("elsewhere", present=True,
                         weights_dir=tmp_path / "other" / "elsewhere")
    library.mark_weights("not-present", present=False)
    read = holdings.read()
    assert read.models == ("here",)
    assert read.holds_model("here") and not read.holds_model("gone")
