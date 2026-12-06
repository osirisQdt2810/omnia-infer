"""``ModelLibraryService.prepare``: runs only ``EnsureEngineStep`` (an ``EngineInstaller``),
never a fetcher; on an unprepared model, ``PUT /admin/selection``-style refusal happens before
``SelectionService`` reaches a fetcher either (covered in ``test_selection_service.py``)."""

from __future__ import annotations

from omnia_infer_client.schemas.common import Kind, Mode

from omnia_infer.catalog import ModelCatalog
from omnia_infer.catalog.model_spec import ModelSpec
from omnia_infer.catalog.model_variant import ModeFit, ModelVariant
from omnia_infer.catalog.offer import AvailabilityResolver, BackendResolver, ModelOffer
from omnia_infer.environment import Environment, MemoryModel, Platform
from omnia_infer.install.install_record import InstallRecord
from omnia_infer.install.model_library import ModelLibrary
from omnia_infer.services.admin.library_service import ModelLibraryService
from omnia_infer.services.jobs import JobBoard
from tests.helpers import until


class FakeEngineInstaller:
    def __init__(self):
        self.calls = []

    def install(self, engine_name, plan, env, *, progress, cancelled):
        self.calls.append((engine_name, plan))
        progress(1, 1)


def _catalog():
    model = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT",
                      variants=(ModelVariant("llamacpp", (Mode.CPU,),
                                             fit={Mode.CPU: ModeFit(1)}),))
    return ModelCatalog([model])


def _service(tmp_path, engine_installer):
    catalog = _catalog()
    resolver = BackendResolver()
    model_offer = ModelOffer(resolver)
    availability = AvailabilityResolver(resolver)
    install_record = InstallRecord(tmp_path / "installed.json")
    model_library = ModelLibrary(tmp_path / "library.json")
    from omnia_infer.home import HomeLayout
    from omnia_infer.install import EngineUninstaller
    from omnia_infer.services.admin.engine_service import EngineService
    from omnia_infer.serving import ModelManager

    home = HomeLayout(tmp_path)
    engine_service = EngineService(install_record, model_library, EngineUninstaller(),
                                   home.engines_dir)
    model_manager = ModelManager({})
    job_board = JobBoard()
    return ModelLibraryService(catalog, model_offer, availability, install_record, model_library,
                               home, engine_installer, job_board, engine_service, model_manager,
                               "0.6.0")


def _env():
    return Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("discrete", 32768))


async def test_prepare_runs_ensure_engine_step_only_never_a_fetcher(tmp_path):
    installer = FakeEngineInstaller()
    service = _service(tmp_path, installer)
    job = service.prepare("m", ["cpu"], _env())
    await until(lambda: job.state in ("done", "failed"))
    assert job.state == "done"
    assert installer.calls and installer.calls[0][0] == "llamacpp"


async def test_prepare_marks_the_model_prepared_in_that_mode(tmp_path):
    installer = FakeEngineInstaller()
    service = _service(tmp_path, installer)
    job = service.prepare("m", ["cpu"], _env())
    await until(lambda: job.state in ("done", "failed"))
    entry = service.model_library.entry("m")
    assert "cpu" in entry.prepared_modes
