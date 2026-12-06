"""``SelectionService.update``: refused at once (``model_not_prepared``/``model_not_offered``)
with nothing changed, never touching a fetcher or ``EngineInstaller`` in that case."""

from __future__ import annotations

import pytest
from omnia_infer_client.schemas.admin.selection import ModelChoice, SelectionUpdate
from omnia_infer_client.schemas.common import Kind, Mode

from omnia_infer.catalog import ModelCatalog
from omnia_infer.catalog.model_spec import ModelSpec
from omnia_infer.catalog.model_variant import ModeFit, ModelVariant
from omnia_infer.catalog.offer import BackendResolver, ModelFilter
from omnia_infer.environment import Environment, MemoryModel, Platform
from omnia_infer.home import HomeLayout, SelectionStore
from omnia_infer.install.model_library import ModelLibrary
from omnia_infer.services.admin.selection_service import SelectionService
from omnia_infer.services.failures import ModelNotOffered, ModelNotPrepared
from omnia_infer.services.jobs import JobBoard
from omnia_infer.serving import ConfigSwap, ModelManager
from tests.helpers import until


def _catalog():
    model = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT",
                      variants=(ModelVariant("llamacpp", (Mode.CPU,),
                                             fit={Mode.CPU: ModeFit(1)}),))
    return ModelCatalog([model])


def _service(tmp_path, *, model_filter=None):
    home = HomeLayout(tmp_path)
    return SelectionService(_catalog(), BackendResolver(), ModelLibrary(tmp_path / "library.json"),
                            home, ModelManager({}), ConfigSwap(),
                            SelectionStore(home.config_file), model_installer=None,
                            job_board=JobBoard(), model_filter=model_filter)


def _env():
    return Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("discrete", 32768))


async def test_an_unprepared_model_is_refused_with_nothing_changed(tmp_path):
    service = _service(tmp_path)
    with pytest.raises(ModelNotPrepared):
        service.update(SelectionUpdate(text=ModelChoice("m", "cpu")), _env())
    assert service.selection_store.read() == {}


async def test_a_filtered_model_is_refused_as_not_offered(tmp_path):
    service = _service(tmp_path, model_filter=ModelFilter("text:nothing-*"))
    with pytest.raises(ModelNotOffered):
        service.update(SelectionUpdate(text=ModelChoice("m", "cpu")), _env())
    assert service.selection_store.read() == {}


async def test_a_prepared_model_with_weights_already_present_updates_with_no_fetch(tmp_path):
    library = ModelLibrary(tmp_path / "library.json")
    library.mark_prepared("m", "cpu", "llamacpp")
    library.mark_weights("m", present=True, weights_mib=0)
    home = HomeLayout(tmp_path)
    service = SelectionService(_catalog(), BackendResolver(), library, home,
                               ModelManager({"cpu": _FakeProbe()}), ConfigSwap(),
                               SelectionStore(home.config_file), model_installer=_PoisonInstaller(),
                               job_board=JobBoard())
    job = service.update(SelectionUpdate(text=ModelChoice("m", "cpu"), load=False), _env())
    await until(lambda: job.state in ("done", "failed"))
    assert job.state == "done"
    assert service.selection_store.read()["text"] == {"model": "m", "mode": "cpu"}


class _PoisonInstaller:
    def fetch(self, *args, **kwargs):
        raise AssertionError("no fetch needed: weights already present")


class _FakeProbe:
    registry_name = "cpu"

    def list_devices(self):
        return []
